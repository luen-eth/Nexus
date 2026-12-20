use super::*;

pub(super) fn visual_repo(repo: &str) -> bool {
    [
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

pub(super) fn read_image(path: &Path) -> Result<String> {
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
    Ok(STANDARD.encode(data))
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
) -> bool {
    if vision {
        if let Some(path) = &chat.attachment {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let remove = ui
                .horizontal(|ui| {
                    ui.add_sized(
                        [ui.available_width() - 90., 23.],
                        eg::Label::new(name.as_ref()).truncate(),
                    )
                    .on_hover_text(name.as_ref());
                    ui.small_button("Remove").clicked()
                })
                .inner;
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
                            chat.attachment = Some(file);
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
                        assert!(!toolbar(ui, &mut chat, vision, thinking, busy, true));
                        assert!(ui.min_rect().right() <= max + 1.);
                    });
                },
            );
        }
    }
    #[test]
    fn settings_are_local_to_the_conversation() {
        let mut c = Conversation::default();
        c.thinking = 512;
        c.attachment = Some("photo.jpg".into());
        let saved = serde_json::to_string(&c).unwrap();
        assert!(!saved.contains("photo.jpg"));
        let restored: Conversation = serde_json::from_str(&saved).unwrap();
        assert_eq!(restored.thinking, 512);
        assert!(restored.attachment.is_none());
        assert!(!thinking(&Spec::from_path("qwen2.5-1.5b.gguf".into())));
    }
}
