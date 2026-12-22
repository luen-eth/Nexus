use super::*;

pub(super) fn follow_sent_message(ui: &mut Ui, pending: &mut bool) {
    if std::mem::take(pending) {
        // Residual wheel motion can otherwise undo the jump in this frame.
        ui.input_mut(|input| input.smooth_scroll_delta.y = 0.);
        ui.scroll_to_cursor(Some(Align::BOTTOM));
    }
}

pub(super) fn back_button(ui: &mut Ui) -> eg::Response {
    navigation_icon(ui, false)
}
pub(super) fn unload_button(ui: &mut Ui) -> eg::Response {
    navigation_icon(ui, true)
}
fn navigation_icon(ui: &mut Ui, unload: bool) -> eg::Response {
    let (id, hint) = if unload {
        ("chat-unload", "Unload model and return to model selection")
    } else {
        ("chat-back", "Back to models · Keep model loaded")
    };
    let (_, rect) = ui.allocate_space(Vec2::splat(32.));
    let response = ui.interact(rect, eg::Id::new(id), eg::Sense::click());
    response.widget_info(|| eg::WidgetInfo::labeled(eg::WidgetType::Button, ui.is_enabled(), hint));
    let style = ui.style().interact(&response);
    let ink = style.fg_stroke.color;
    let p = ui.painter();
    p.rect_filled(rect, 8, style.weak_bg_fill);
    let at = |x, y| rect.center() + eg::vec2(x, y);
    if unload {
        p.add(eg::Shape::convex_polygon(
            vec![at(0., -7.), at(8., 2.), at(-8., 2.)],
            ink,
            Stroke::NONE,
        ));
        p.rect_filled(eg::Rect::from_min_max(at(-8., 4.), at(8., 7.)), 1, ink);
    } else {
        let stroke = Stroke::new(1.9_f32, ink);
        p.line_segment([at(-7., 0.), at(8., 0.)], stroke);
        p.add(eg::Shape::line(
            vec![at(-1., -6.), at(-7., 0.), at(-1., 6.)],
            stroke,
        ));
    }
    response
        .on_hover_cursor(eg::CursorIcon::PointingHand)
        .on_hover_text(hint)
}

fn violet(ui: &Ui) -> C {
    if ui.visuals().dark_mode {
        C::from_rgb(190, 182, 255)
    } else {
        C::from_rgb(81, 65, 196)
    }
}
fn tint(ui: &Ui) -> C {
    if ui.visuals().dark_mode {
        C::from_rgb(49, 47, 82)
    } else {
        C::from_rgb(239, 237, 255)
    }
}

pub(super) fn heading(ui: &mut Ui, count: usize) -> bool {
    if count == 0 {
        ui.add_space(22.);
        let browse = ui
            .vertical_centered(|ui| {
                title(ui, "Choose your first chat model");
                label(ui, "Download a model to start chatting locally.");
                ui.add_space(6.);
                primary(ui, "Browse chat models")
            })
            .inner;
        ui.add_space(22.);
        return browse;
    }
    ui.horizontal(|ui| {
        ui.label(Text::new("Choose a chat model").size(19.).strong());
        Frame::new()
            .inner_margin(eg::Margin::symmetric(8, 3))
            .corner_radius(10)
            .fill(tint(ui))
            .show(ui, |ui| {
                ui.label(
                    Text::new(format!("{count} local"))
                        .color(violet(ui))
                        .size(12.),
                );
            });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                Button::new(Text::new("+  Browse models").color(violet(ui)).strong())
                    .corner_radius(8)
                    .fill(tint(ui)),
            )
            .clicked()
        })
        .inner
    })
    .inner
}

fn profile_labels(spec: &Spec) -> (String, String) {
    let mut name = chat_header::title_for(&spec.id);
    if let Some(base) = spec.id.strip_suffix(&format!("-{}", spec.backend)) {
        if base.eq_ignore_ascii_case("gemma-4-12b-it") {
            name = "Gemma 4 12B".into();
        }
        if base.eq_ignore_ascii_case("gemma-4-e2b-it") {
            name = "Gemma 4 E2B".into();
        }
        if let Some(size) = base
            .strip_prefix("Qwen2.5-")
            .and_then(|s| s.strip_suffix("-Instruct"))
        {
            name = format!("Qwen 2.5 {size} Instruct");
        }
    }
    let detail = if spec.gguf() {
        #[cfg(windows)]
        {
            format!("GGUF   ·   {} token context", spec.window())
        }
        #[cfg(not(windows))]
        {
            "GGUF".into()
        }
    } else if spec
        .path
        .extension()
        .is_some_and(|v| v.eq_ignore_ascii_case("onnx"))
    {
        "ONNX".into()
    } else {
        "OpenVINO".into()
    };
    (name, detail)
}

pub(super) fn profile(
    ui: &mut Ui,
    spec: &Spec,
    pending: bool,
    loaded: bool,
    enabled: bool,
) -> bool {
    let dark = ui.visuals().dark_mode;
    ui.add_space(3.);
    let (line, _) = ui.allocate_exact_size(eg::vec2(ui.available_width(), 1.), eg::Sense::hover());
    ui.painter().rect_filled(
        line,
        0,
        if dark {
            C::from_rgb(49, 55, 75)
        } else {
            C::from_rgb(232, 234, 244)
        },
    );
    let (name, detail) = profile_labels(spec);
    ui.horizontal(|ui| {
        ui.set_height(50.);
        ui.spacing_mut().item_spacing.x = 12.;
        let row = ui.available_rect_before_wrap();
        brand::show_sized(ui, &spec.path, &spec.id, 40.);
        // Keep the capability columns independent of device badge and action widths.
        let gap = ui.spacing().item_spacing.x;
        let icons_left = (row.center().x - 26.).min(row.right() - 206. - 52. - gap);
        let w = (icons_left - ui.next_widget_position().x - gap).max(60.);
        let (text_rect, _) = ui.allocate_exact_size(eg::vec2(w, 40.), eg::Sense::hover());
        {
            let ui = &mut ui.new_child(
                eg::UiBuilder::new()
                    .max_rect(text_rect)
                    .layout(Layout::top_down(Align::Min)),
            );
            ui.spacing_mut().item_spacing.y = 2.;
            ui.add(eg::Label::new(Text::new(name).size(16.).strong()).truncate())
                .on_hover_text(&spec.id);
            ui.add(
                eg::Label::new(Text::new(&detail).size(13.).color(if dark {
                    SOFT
                } else {
                    C::from_rgb(84, 95, 122)
                }))
                .truncate(),
            )
            .on_hover_text(detail);
        }
        if capabilities::thinking(spec) {
            capabilities::brain(ui);
        } else {
            ui.allocate_space(eg::vec2(19., 18.));
        }
        if capabilities::vision(spec) {
            capabilities::eye(ui);
        } else {
            ui.allocate_space(eg::vec2(21., 18.));
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let activate = ui
                .add_enabled(
                    enabled,
                    Button::new(
                        Text::new(if pending {
                            "Loading…"
                        } else if loaded {
                            "Open chat"
                        } else {
                            "Load & chat"
                        })
                        .color(C::WHITE)
                        .strong(),
                    )
                    .min_size(eg::vec2(116., 35.))
                    .fill(ACC)
                    .corner_radius(9),
                )
                .clicked();
            if pending {
                ui.spinner();
            } else {
                let (bg, fg) = match (spec.backend.as_str(), dark) {
                    ("NPU", false) => (C::from_rgb(223, 247, 241), C::from_rgb(0, 106, 85)),
                    ("NPU", true) => (C::from_rgb(22, 62, 61), MINT),
                    ("CPU", false) => (C::from_rgb(235, 240, 249), C::from_rgb(61, 81, 118)),
                    ("CPU", true) => (C::from_rgb(44, 55, 79), SOFT),
                    _ => (tint(ui), violet(ui)),
                };
                let font = eg::FontId::proportional(12.);
                let glyphs = ui.painter().layout_no_wrap(spec.backend.clone(), font, fg);
                let (badge, hover) = ui.allocate_exact_size(
                    eg::vec2((glyphs.size().x + 20.).max(54.), 25.),
                    eg::Sense::hover(),
                );
                ui.painter().rect_filled(badge, 8, bg);
                ui.painter()
                    .galley(badge.center() - glyphs.size() / 2., glyphs, fg);
                hover.on_hover_text("Preferred device");
            }
            activate
        })
        .inner
    })
    .inner
}

pub(super) fn question(ui: &mut Ui, text: &str) {
    let width = (ui.available_width() * 0.76).min(630.);
    let font = eg::FontId::proportional(15.);
    let galley = ui
        .painter()
        .layout(text.to_owned(), font, C::WHITE, width - 30.);
    ui.horizontal(|ui| {
        ui.add_space(
            (ui.available_width() - galley.size().x - 30. - ui.spacing().item_spacing.x).max(0.),
        );
        Frame::new()
            .corner_radius(eg::CornerRadius {
                nw: 16,
                ne: 16,
                sw: 16,
                se: 4,
            })
            .fill(ACC)
            .inner_margin(eg::Margin::symmetric(15, 10))
            .show(ui, |ui| {
                ui.add(eg::Label::new(galley).selectable(true));
            });
    });
}

pub(super) fn reply(ui: &mut Ui, spec: &Spec, text: &str) {
    ui.horizontal(|ui| {
        brand::show_sized(ui, &spec.path, &spec.id, 30.);
        ui.add(
            eg::Label::new(
                Text::new(chat_header::title_for(&spec.id))
                    .size(15.)
                    .strong(),
            )
            .truncate(),
        )
        .on_hover_text(&spec.id);
    });
    ui.set_max_width(ui.available_width().min(760.));
    markdown::show(ui, text);
}
pub(super) fn actions(ui: &mut Ui, rate: Option<f64>, text: &str) {
    let speed = rate.map_or_else(|| "— tok/s".into(), |v| format!("{v:.2} tok/s"));
    Frame::new()
        .fill(tint(ui))
        .inner_margin(eg::Margin::symmetric(9, 4))
        .corner_radius(8)
        .show(ui, |ui| {
            ui.label(Text::new(speed).size(13.).color(violet(ui)).strong());
        });
    let id = ui.id().with("copy reply");
    let copied = ui
        .data(|d| d.get_temp::<Instant>(id))
        .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
    let hint = if copied { "Copied" } else { "Copy reply" };
    let response = ui
        .add_enabled(
            !text.is_empty(),
            Button::new("").min_size(Vec2::splat(30.)).frame(false),
        )
        .on_hover_text(hint);
    response
        .widget_info(|| eg::WidgetInfo::labeled(eg::WidgetType::Button, response.enabled(), hint));
    let center = response.rect.center();
    let painter = ui.painter();
    if response.hovered() || response.has_focus() {
        painter.rect_filled(response.rect, 7, tint(ui));
    }
    let color = if copied {
        if ui.visuals().dark_mode {
            MINT
        } else {
            C::from_rgb(0, 125, 91)
        }
    } else if response.hovered() {
        violet(ui)
    } else {
        ui.visuals().text_color()
    };
    let pen = Stroke::new(1.6_f32, color);
    if copied {
        painter.add(eg::Shape::line(
            vec![
                center + eg::vec2(-6., 0.),
                center + eg::vec2(-2., 4.),
                center + eg::vec2(6., -5.),
            ],
            pen,
        ));
    } else {
        let front = eg::Rect::from_center_size(center + eg::vec2(2., 2.), eg::vec2(11., 12.));
        painter.rect_stroke(front, 2, pen, eg::StrokeKind::Middle);
        painter.add(eg::Shape::line(
            vec![
                center + eg::vec2(-6., 4.),
                center + eg::vec2(-7.5, 4.),
                center + eg::vec2(-7.5, -6.),
                center + eg::vec2(-6., -8.),
                center + eg::vec2(3., -8.),
                center + eg::vec2(3., -6.5),
            ],
            pen,
        ));
    }
    if response.clicked() {
        ui.ctx().copy_text(text.to_owned());
        ui.data_mut(|d| d.insert_temp(id, Instant::now()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn copy_button_emits_reply() {
        let ctx = eg::Context::default();
        let mut target = eg::Pos2::ZERO;
        for phase in 0..3 {
            let mut raw = eg::RawInput::default();
            if phase != 0 {
                raw.events.push(eg::Event::PointerMoved(target));
                raw.events.push(eg::Event::PointerButton {
                    pos: target,
                    button: eg::PointerButton::Primary,
                    pressed: phase == 1,
                    modifiers: eg::Modifiers::NONE,
                });
            }
            let output = ctx.run(raw, |ctx| {
                eg::CentralPanel::default().show(ctx, |ui| {
                    let row = ui.horizontal(|ui| actions(ui, Some(2.73), "Selam! Nasılsınız?"));
                    target = row.response.rect.right_center() - eg::vec2(15., 0.);
                });
            });
            if phase == 2 {
                assert!(output.platform_output.commands.iter().any(
                    |cmd| matches!(cmd,eg::OutputCommand::CopyText(t) if t=="Selam! Nasılsınız?")
                ));
            }
        }
    }
    #[test]
    fn sending_follows_the_last_message_after_scrolling_up() {
        let ctx = eg::Context::default();
        let mut pending = false;
        let frame = |events, follow: &mut bool| {
            let mut offset = 0.;
            let _ = ctx.run(
                eg::RawInput {
                    events,
                    ..Default::default()
                },
                |ctx| {
                    eg::CentralPanel::default().show(ctx, |ui| {
                        let shown = eg::ScrollArea::vertical()
                            .max_height(100.)
                            .stick_to_bottom(true)
                            .animated(false)
                            .show(ui, |ui| {
                                ui.add_space(800.);
                                ui.label("Last user message");
                                follow_sent_message(ui, follow);
                            });
                        offset = shown.state.offset.y;
                    });
                },
            );
            offset
        };
        let bottom = frame(vec![], &mut pending);
        assert!(bottom > 600.);
        let up = frame(
            vec![
                eg::Event::PointerMoved(eg::pos2(50., 50.)),
                eg::Event::MouseWheel {
                    unit: eg::MouseWheelUnit::Point,
                    delta: eg::vec2(0., 8.),
                    modifiers: Default::default(),
                },
            ],
            &mut pending,
        );
        assert!(up < bottom);
        pending = true;
        let after = frame(vec![], &mut pending);
        assert!(!pending);
        assert!((after - bottom).abs() < 1., "{after} vs {bottom}");
    }
    #[test]
    fn profile_names_align_with_or_without_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        for part in [
            "vision_embeddings_model.xml",
            "vision_embeddings_model.bin",
            "text_embeddings_per_layer_model.xml",
        ] {
            fs::write(dir.path().join(format!("openvino_{part}")), []).unwrap();
        }
        let mut spec = Spec::from_path(dir.path().into());
        spec.id = "First model".into();
        spec.task = Task::Chat;
        assert!(capabilities::vision(&spec) && capabilities::thinking(&spec));
        let out = eg::Context::default().run(Default::default(), |ctx| {
            eg::CentralPanel::default().show(ctx, |ui| {
                profile(ui, &spec, false, false, true);
                let mut long = spec.clone();
                long.id = "Long model ".repeat(10);
                profile(ui, &long, false, true, true);
                let mut plain = spec.clone();
                plain.id = "Second model".into();
                plain.path = dir.path().join("plain");
                profile(ui, &plain, false, true, true);
            });
        });
        let x = |prefix: &str| {
            out.shapes
                .iter()
                .find_map(|s| match &s.shape {
                    eg::Shape::Text(t) if t.galley.text().starts_with(prefix) => Some(t.pos.x),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(x("First"), x("Second"));
        let eyes: Vec<_> = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                eg::Shape::Circle(c) if (c.radius - 2.65).abs() < 0.01 => Some(c.center.x),
                _ => None,
            })
            .collect();
        assert_eq!(eyes.len(), 2);
        assert_eq!(eyes[0], eyes[1]);
    }
    #[test]
    fn layout_fits_both_themes() {
        let ctx = eg::Context::default();
        for (width, dark) in [(570., true), (570., false), (840., false)] {
            ctx.set_visuals(if dark {
                eg::Visuals::dark()
            } else {
                eg::Visuals::light()
            });
            let mut spec = Spec::from_path("example.xml".into());
            spec.id = "Gemma-4-E2B-IT-CPU".into();
            spec.backend = "CPU".into();
            assert_eq!(profile_labels(&spec).0, "Gemma 4 E2B");
            let _ = ctx.run(
                eg::RawInput {
                    screen_rect: Some(eg::Rect::from_min_size(
                        eg::Pos2::ZERO,
                        eg::vec2(width, 1100.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    eg::CentralPanel::default().show(ctx, |ui| {
                        let edge = ui.max_rect().right();
                        heading(ui, 4);
                        profile(ui, &spec, false, false, true);
                        profile(ui, &spec, false, true, true);
                        spec.id = "a long custom profile ".repeat(7);
                        profile(ui, &spec, true, false, false);
                        question(ui, "selam");
                        question(ui, &"uzun bir soru ".repeat(42));
                        reply(ui, &spec, "Selam! Nasılsınız?");
                        ui.horizontal(|ui| actions(ui, Some(2.73), "Selam!"));
                        assert!(ui.min_rect().right() <= edge + 1.);
                    });
                },
            );
        }
    }
}

#[cfg(all(windows, test))]
#[tokio::test]
#[ignore = "Requires NEXUS_TEST_GGUF and the packaged llama directory beside the test binary"]
async fn chat_back_and_unload() -> Result<()> {
    let home = tempfile::tempdir()?;
    let db = Manager::open(home.path().into(), Runtime::new("missing"))?;
    let mut spec = Spec::from_path(std::env::var("NEXUS_TEST_GGUF")?.into());
    spec.backend = "CPU".into();
    spec.context = Some(2048);
    let slot = db.fixture(spec.clone())?;
    db.load(&slot)?;
    let ctx = eg::Context::default();
    let logo = ctx.load_texture(
        "test",
        eg::ColorImage::new([1, 1], C::WHITE),
        Default::default(),
    );
    let mut app = App::new(db, Default::default(), logo);
    app.selection = spec.id;
    app.conversation.input = "draft".into();
    let frame = |app: &mut App, events| {
        ctx.run(
            eg::RawInput {
                events,
                screen_rect: Some(eg::Rect::from_min_size(
                    eg::Pos2::ZERO,
                    eg::vec2(880., 800.),
                )),
                ..Default::default()
            },
            |ctx| {
                eg::CentralPanel::default().show(ctx, |ui| app.chat(ui));
            },
        )
    };
    for (label, picker, loaded) in [
        ("Back to models", true, true),
        ("Open chat", false, true),
        ("Unload", true, false),
    ] {
        frame(&mut app, vec![]);
        let out = frame(&mut app, vec![]);
        let pos = if label == "Back to models" {
            let back = ctx
                .read_response(eg::Id::new("chat-back"))
                .unwrap()
                .rect
                .center();
            let unload = ctx
                .read_response(eg::Id::new("chat-unload"))
                .unwrap()
                .rect
                .center();
            assert!(unload.x - back.x > 700. && (unload.y - back.y).abs() < 1.);
            back
        } else if !loaded {
            ctx.read_response(eg::Id::new("chat-unload"))
                .expect("Missing unload icon")
                .rect
                .center()
        } else {
            out.shapes
                .iter()
                .find_map(|s| match &s.shape {
                    eg::Shape::Text(t) if t.galley.text().contains(label) => {
                        Some(t.pos + t.galley.size() * 0.5)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("Missing action {label}"))
        };
        for pressed in [true, false] {
            frame(
                &mut app,
                vec![
                    eg::Event::PointerMoved(pos),
                    eg::Event::PointerButton {
                        pos,
                        button: eg::PointerButton::Primary,
                        pressed,
                        modifiers: Default::default(),
                    },
                ],
            );
        }
        if !loaded {
            assert!(matches!(
                app.rx.recv_timeout(Duration::from_secs(10))?,
                Event::ChatModel(Ok(None))
            ));
        }
        assert_eq!(app.picking_chat, picker, "{label}");
        assert_eq!(slot.ready(), loaded, "{label}");
        assert_eq!(app.conversation.input, "draft");
    }
    Ok(())
}
