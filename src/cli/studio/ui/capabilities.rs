use super::*;

pub(super) fn visual_repo(repo: &str) -> bool {
    [
        hub::GEMMA_12B,
        "OpenVINO/Qwen3-VL-2B-Instruct-int4-ov",
        "OpenVINO/gemma-4-E2B-it-int4-cw-ov",
    ]
    .iter()
    .any(|id| id.eq_ignore_ascii_case(repo))
}
pub(super) fn visual_path(path: &Path) -> bool {
    path.join("openvino_vision_embeddings_model.xml").is_file()
        && path.join("openvino_vision_embeddings_model.bin").is_file()
}
pub(super) fn vision(spec: &Spec) -> bool {
    matches!(spec.task, Task::Chat | Task::Vlm) && !spec.gguf() && visual_path(&spec.path)
}

pub(super) fn thinking(spec: &Spec) -> bool {
    if spec.task != Task::Chat {
        return false;
    }
    let name = spec
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if spec.gguf() {
        return cfg!(windows)
            && (name.starts_with("gemma-4-")
                || name.starts_with("deepseek-r1-distill-")
                || name.starts_with("qwen3-"));
    }
    spec.path
        .join("openvino_text_embeddings_per_layer_model.xml")
        .is_file()
        || (name.contains("gemma-4-12b-it-int4-ov") && visual_path(&spec.path))
        || (name.contains("qwen3-")
            && !name.contains("qwen3-vl")
            && spec.path.join("openvino_model.xml").is_file())
}

pub(super) fn brain(ui: &mut Ui) {
    let (rect, r) = ui.allocate_exact_size(eg::vec2(19., 18.), eg::Sense::hover());
    paint_brain(ui, rect.center());
    r.on_hover_text("Adjustable thinking");
}
fn paint_brain(ui: &Ui, c: eg::Pos2) {
    let ink = if ui.visuals().dark_mode {
        MINT
    } else {
        C::from_rgb(0, 128, 100)
    };
    let pen = Stroke::new(1.45_f32, ink);
    for side in [-1., 1.] {
        let at = |x: f32, y| c + eg::vec2(side * x, y);
        let mut line = Vec::new();
        for (x, y, r, start, end) in [
            (3., -5., 2.5, -std::f32::consts::PI, 0.),
            (5., -2., 2.5, -1.45, 0.6),
            (5., 1.8, 3., -0.8, 1.4),
            (3., 4.8, 2.6, 0., std::f32::consts::PI),
        ] {
            for i in 0..=10 {
                let a = start + (end - start) * i as f32 / 10.;
                line.push(at(x + r * a.cos(), y + r * a.sin()));
            }
        }
        line.push(line[0]);
        ui.painter().add(eg::Shape::line(line, pen));
        ui.painter().line_segment([at(0.6, 1.7), at(3., -0.7)], pen);
        ui.painter().line_segment([at(5.5, -4.8), at(4., -3.)], pen);
    }
}
pub(super) fn eye(ui: &mut Ui) {
    let (rect, r) = ui.allocate_exact_size(eg::vec2(21., 18.), eg::Sense::hover());
    paint_eye(ui, rect.center());
    r.on_hover_text("Vision · Understands images");
}
fn paint_eye(ui: &Ui, c: eg::Pos2) {
    let color = if ui.visuals().dark_mode {
        C::from_rgb(255, 206, 37)
    } else {
        C::from_rgb(185, 124, 0)
    };
    for sign in [-1., 1.] {
        let points = (0..=20)
            .map(|i| {
                let x = i as f32 / 10. - 1.;
                c + eg::vec2(9. * x, sign * 5.8 * (1. - x * x))
            })
            .collect();
        ui.painter()
            .add(eg::Shape::line(points, Stroke::new(1.6_f32, color)));
    }
    ui.painter()
        .circle_stroke(c, 2.65, Stroke::new(1.5_f32, color));
}

pub(super) struct Attachment {
    pub data: Vec<u8>,
    pub thumbnail: Thumbnail,
}
#[derive(Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Thumbnail {
    png: String,
    #[serde(skip)]
    texture: std::cell::OnceCell<Option<eg::TextureHandle>>,
}
impl Thumbnail {
    pub fn show(&self, ui: &mut Ui, bounds: Vec2) {
        self.draw(ui, bounds);
    }
    fn draw(&self, ui: &mut Ui, bounds: Vec2) -> Option<eg::Rect> {
        let texture = self.texture.get_or_init(|| {
            if self.png.len() > 256 * 1024 {
                return None;
            }
            let bytes = STANDARD.decode(&self.png).ok()?;
            let (w, h) = image::ImageReader::with_format(
                std::io::Cursor::new(&bytes),
                image::ImageFormat::Png,
            )
            .into_dimensions()
            .ok()?;
            if w > 192 || h > 144 {
                return None;
            }
            let rgba = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
                .ok()?
                .to_rgba8();
            Some(ui.ctx().load_texture(
                "chat thumbnail",
                eg::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba),
                eg::TextureOptions::LINEAR,
            ))
        });
        let tex = texture.as_ref()?;
        let size = tex.size_vec2();
        let scale = (bounds.x / size.x).min(bounds.y / size.y);
        Some(
            ui.add(eg::Image::new((tex.id(), size * scale)).corner_radius(7))
                .rect,
        )
    }
    fn removable(&self, ui: &mut Ui) -> bool {
        let Some(rect) = self.draw(ui, eg::vec2(76., 54.)) else {
            return false;
        };
        let center = rect.right_top() + eg::vec2(-11., 11.);
        let hit = eg::Rect::from_center_size(center, Vec2::splat(22.));
        let response = ui.interact(hit, ui.id().with("remove-attachment"), eg::Sense::click());
        response.widget_info(|| {
            eg::WidgetInfo::labeled(eg::WidgetType::Button, ui.is_enabled(), "Remove image")
        });
        if ui.rect_contains_pointer(rect)
            || response.hovered()
            || response.has_focus()
            || response.is_pointer_button_down_on()
        {
            let p = ui.painter();
            let active = response.hovered() || response.has_focus();
            p.circle_filled(
                center,
                8.,
                C::from_black_alpha(if active { 222 } else { 170 }),
            );
            if response.has_focus() {
                p.circle_stroke(center, 8.5, Stroke::new(1_f32, C::WHITE));
            }
            for dy in [-3., 3.] {
                let d = eg::vec2(3., dy);
                p.line_segment([center - d, center + d], Stroke::new(1.5_f32, C::WHITE));
            }
        }
        response
            .on_hover_cursor(eg::CursorIcon::PointingHand)
            .on_hover_text("Remove image")
            .clicked()
    }
}
pub(super) fn read_image(path: &Path) -> Result<Attachment> {
    ensure!(
        fs::metadata(path)?.len() <= 32 * 1024 * 1024,
        "Choose an image up to 32 MB"
    );
    let data = fs::read(path)?;
    let reader = image::ImageReader::new(std::io::Cursor::new(&data)).with_guessed_format()?;
    ensure!(
        matches!(
            reader.format(),
            Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)
        ),
        "Choose a JPEG or PNG"
    );
    let (w, h) = reader.into_dimensions()?;
    ensure!(
        u64::from(w) * u64::from(h) <= 25_000_000,
        "Choose an image up to 25 megapixels"
    );
    let img = image::load_from_memory(&data)?
        .thumbnail(192, 144)
        .to_rgba8();
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(Attachment {
        data,
        thumbnail: Thumbnail {
            png: STANDARD.encode(png.into_inner()),
            texture: Default::default(),
        },
    })
}

fn pill(ui: &mut Ui, title: &str, menu: bool, active: bool) -> eg::Response {
    let dark = ui.visuals().dark_mode;
    let fill = match (active, dark) {
        (true, true) => C::from_rgb(36, 61, 62),
        (true, false) => C::from_rgb(226, 248, 241),
        (false, true) => C::from_rgb(42, 47, 66),
        (false, false) => C::from_rgb(241, 243, 250),
    };
    let ink = if dark {
        C::from_rgb(230, 234, 248)
    } else {
        C::from_rgb(37, 47, 74)
    };
    let font = eg::FontId::proportional(13.);
    let galley = ui.painter().layout_no_wrap(title.to_string(), font, ink);
    let w = galley.size().x + if menu { 68. } else { 50. };
    let r = ui
        .add(
            Button::new("")
                .min_size(eg::vec2(w, 34.))
                .fill(fill)
                .stroke(Stroke::NONE)
                .corner_radius(17),
        )
        .on_hover_cursor(eg::CursorIcon::PointingHand);
    r.widget_info(|| eg::WidgetInfo::labeled(eg::WidgetType::Button, r.enabled(), title));
    let rect = r.rect;
    if r.hovered() || r.has_focus() {
        ui.painter()
            .rect_stroke(rect, 17, Stroke::new(1_f32, ACC), eg::StrokeKind::Inside);
    }
    let c = rect.left_center() + eg::vec2(20., 0.);
    if menu {
        paint_brain(ui, c);
        let a = rect.right_center() - eg::vec2(17., 1.);
        ui.painter().add(eg::Shape::line(
            vec![
                a - eg::vec2(4., 2.),
                a + eg::vec2(0., 2.),
                a + eg::vec2(4., -2.),
            ],
            Stroke::new(1.5_f32, ink),
        ));
    } else {
        paint_eye(ui, c);
    }
    ui.painter().galley(
        rect.left_center() + eg::vec2(37., -galley.size().y / 2.),
        galley,
        ink,
    );
    r
}
pub(super) fn toolbar(
    ui: &mut Ui,
    chat: &mut Conversation,
    vision: bool,
    thinking: bool,
    busy: bool,
    valid: bool,
    error: &mut String,
) -> bool {
    if vision {
        if let Some(image) = &chat.attachment {
            let remove = ui.horizontal(|ui| image.thumbnail.removable(ui)).inner;
            if remove {
                chat.attachment = None;
            }
        }
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.;
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                if thinking {
                    let id = ui.make_persistent_id(("thinking", &chat.id));
                    let r = pill(
                        ui,
                        &format!("Thinking  ·  {}", level(chat.thinking)),
                        true,
                        chat.thinking > 0,
                    );
                    if r.clicked() {
                        ui.memory_mut(|m| m.toggle_popup(id));
                    }
                    eg::popup::popup_above_or_below_widget(
                        ui,
                        id,
                        &r,
                        eg::AboveOrBelow::Above,
                        eg::PopupCloseBehavior::CloseOnClick,
                        |ui| {
                            ui.set_min_width(192.);
                            ui.spacing_mut().item_spacing.y = 4.;
                            for n in [0, 128, 512, 1024] {
                                let caption = if n == 0 {
                                    "Off    ·    Direct answer".to_string()
                                } else {
                                    format!("{}    ·    +{n} tokens", level(n))
                                };
                                ui.selectable_value(&mut chat.thinking, n, caption);
                            }
                            label(ui, "OpenVINO shares the budget with the reply.");
                        },
                    );
                }
                if vision {
                    if pill(
                        ui,
                        if chat.attachment.is_some() {
                            "Replace image"
                        } else {
                            "Attach image"
                        },
                        false,
                        false,
                    )
                    .on_hover_text(
                        "Sent once with your next message. Images are not saved in chat history.",
                    )
                    .clicked()
                    {
                        if let Some(file) = rfd::FileDialog::new()
                            .add_filter("Image", &["jpg", "jpeg", "png"])
                            .pick_file()
                        {
                            match read_image(&file) {
                                Ok(image) => chat.attachment = Some(image),
                                Err(e) => *error = e.to_string(),
                            }
                        }
                    }
                }
            });
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let hint = if busy { "Stop" } else { "Send · Enter" };
            let enabled = busy || valid;
            let r = ui
                .add_enabled(
                    enabled,
                    Button::new("")
                        .min_size(Vec2::splat(36.))
                        .fill(if busy { C::from_rgb(190, 56, 78) } else { ACC })
                        .stroke(Stroke::NONE)
                        .corner_radius(18),
                )
                .on_hover_text(hint);
            r.widget_info(|| eg::WidgetInfo::labeled(eg::WidgetType::Button, enabled, hint));
            let c = r.rect.center();
            if busy {
                ui.painter().rect_filled(
                    eg::Rect::from_center_size(c, Vec2::splat(12.)),
                    3,
                    C::WHITE,
                );
            } else {
                let pen = Stroke::new(2_f32, if enabled { C::WHITE } else { C::from_gray(204) });
                ui.painter()
                    .line_segment([c + eg::vec2(0., 7.), c - eg::vec2(0., 7.)], pen);
                ui.painter().add(eg::Shape::line(
                    vec![
                        c - eg::vec2(7., 0.),
                        c - eg::vec2(0., 7.),
                        c + eg::vec2(7., 0.),
                    ],
                    pen,
                ));
            }
            if ui.available_width() > 215. && !busy {
                label(ui, "Shift + Enter for a new line");
            }
            r.clicked()
        })
        .inner
    })
    .inner
}
fn level(n: u32) -> &'static str {
    match n {
        128 => "Low",
        512 => "Medium",
        1024 => "High",
        _ => "Off",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Requires Intel NPU, NEXUS_PYTHON and NEXUS_TEST_GEMMA pointing to an OpenVINO Gemma 4 E2B export"]
    fn gemma_npu_handles_long_history() -> Result<()> {
        let mut session =
            Runtime::default().load(std::env::var("NEXUS_TEST_GEMMA")?, Task::Chat, "NPU")?;
        for count in [50, 210] {
            let mut messages = vec![];
            for _ in 0..count {
                messages.push(json!({"role":"user","content":"What color is the sky?"}));
                messages.push(json!({"role":"assistant","content":"Blue."}));
            }
            messages.push(json!({"role":"user","content":"What is the capital of France? Answer in one word."}));
            let answer =
                session.infer(json!({"messages":messages,"max_tokens":18,"fit_history":true}))?;
            assert!(answer["text"]
                .as_str()
                .unwrap_or_default()
                .to_lowercase()
                .contains("paris"));
        }
        Ok(())
    }
    #[test]
    #[ignore = "Requires Intel NPU, NEXUS_PYTHON and NEXUS_TEST_GEMMA_12B"]
    fn gemma_12b_npu_replies() -> Result<()> {
        let path =
            PathBuf::from(std::env::var_os("NEXUS_TEST_GEMMA_12B").context("Set model folder")?);
        let config: Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
        assert_eq!(config["model_type"], "gemma4_unified");
        let start = Instant::now();
        let mut session = Runtime::default().load(path, Task::Chat, "NPU")?;
        assert_eq!(session.info["devices"], json!(["NPU", "CPU"]));
        println!(
            "Loaded in {:?}, worker {}, {:?}",
            start.elapsed(),
            session.pid(),
            session.info
        );
        for (question, expected) in [
            (
                "What is the capital of France? Reply with one word.",
                "paris",
            ),
            (
                "Türkiye'nin başkenti neresidir? Tek kelimeyle cevap ver.",
                "ankara",
            ),
            ("What is 17 plus 26? Reply only with the result.", "43"),
        ] {
            let answer = session.infer(json!({
                "messages":[{"role":"user","content":question}],
                "max_tokens":32,"fit_history":true
            }))?;
            println!("{question} {answer}");
            assert!(answer["allocated"].as_u64().unwrap_or_default() > 0);
            assert!(answer["text"]
                .as_str()
                .unwrap_or_default()
                .to_lowercase()
                .contains(expected));
        }
        Ok(())
    }
    #[test]
    fn vision_requires_a_visual_export() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Spec::from_path(dir.path().to_owned());
        s.task = Task::Chat;
        s.id = "Gemma-4-E2B".into();
        assert!(!vision(&s));
        for ext in ["xml", "bin"] {
            fs::write(
                dir.path()
                    .join(format!("openvino_vision_embeddings_model.{ext}")),
                [],
            )
            .unwrap();
        }
        assert!(vision(&s));
        s.task = Task::Detect;
        assert!(!vision(&s));
        assert!(!visual_repo("unsloth/gemma-4-E2B-it-GGUF"));
        assert!(visual_repo("OpenVINO/Qwen3-VL-2B-Instruct-int4-ov"));
    }
    #[test]
    fn toolbar_fits_narrow_chat() {
        let ctx = eg::Context::default();
        let mut chat = Conversation::default();
        chat.thinking = 512;
        for (vision, thinking, busy) in [
            (true, true, false),
            (false, false, false),
            (false, true, true),
            (true, false, false),
        ] {
            let _ = ctx.run(
                eg::RawInput {
                    screen_rect: Some(eg::Rect::from_min_size(
                        eg::Pos2::ZERO,
                        eg::vec2(560., 250.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    eg::CentralPanel::default().show(ctx, |ui| {
                        let max = ui.max_rect().right();
                        assert!(!toolbar(
                            ui,
                            &mut chat,
                            vision,
                            thinking,
                            busy,
                            true,
                            &mut String::new()
                        ));
                        assert!(ui.min_rect().right() <= max + 1.);
                    });
                },
            );
        }
    }
    #[test]
    fn attachment_remove_is_hover_only_and_clickable() {
        let ctx = eg::Context::default();
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("preview.png");
        image::RgbaImage::new(54, 54).save(&file).unwrap();
        let image = read_image(&file).unwrap();
        let mut clicked = false;
        let mut frame = |events| {
            let out = ctx.run(
                eg::RawInput {
                    events,
                    ..Default::default()
                },
                |ctx| {
                    eg::CentralPanel::default().show(ctx, |ui| {
                        clicked |= ui.horizontal(|ui| image.thumbnail.removable(ui)).inner;
                    });
                },
            );
            out.shapes.iter().find_map(|s| match &s.shape {
                eg::Shape::Circle(c) if c.radius == 8. => Some(c.center),
                _ => None,
            })
        };
        assert!(frame(vec![]).is_none());
        let center =
            frame(vec![eg::Event::PointerMoved(eg::pos2(24., 35.))]).expect("hover reveals remove");
        assert!(frame(vec![eg::Event::PointerMoved(eg::pos2(300., 300.))]).is_none());
        for pressed in [true, false] {
            frame(vec![
                eg::Event::PointerMoved(center),
                eg::Event::PointerButton {
                    pos: center,
                    button: eg::PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                },
            ]);
        }
        assert!(clicked);
    }
    #[test]
    fn settings_are_local_to_the_conversation() {
        let mut c = Conversation::default();
        c.thinking = 512;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("photo.png");
        image::RgbaImage::new(720, 360).save(&path).unwrap();
        c.attachment = Some(read_image(&path).unwrap());
        let saved = serde_json::to_string(&c).unwrap();
        assert!(!saved.contains("photo.png"));
        assert!(!saved.contains(&c.attachment.as_ref().unwrap().thumbnail.png));
        let attached = c.attachment.take().unwrap();
        c.thumbnails.insert(0, attached.thumbnail);
        let saved = serde_json::to_string(&c).unwrap();
        assert!(!saved.contains("photo.png") && !saved.contains(&STANDARD.encode(attached.data)));
        let restored: Conversation = serde_json::from_str(&saved).unwrap();
        assert_eq!(restored.thinking, 512);
        let thumb = STANDARD.decode(&restored.thumbnails[&0].png).unwrap();
        let decoded = image::load_from_memory(&thumb).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (192, 96));
        assert!(restored.attachment.is_none());
        assert!(!thinking(&Spec::from_path("qwen2.5-1.5b.gguf".into())));
    }
}
