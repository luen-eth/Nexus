use super::*;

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

pub(super) fn profile(ui: &mut Ui, spec: &Spec, pending: bool, enabled: bool) -> bool {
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
        brand::show_sized(ui, &spec.path, &spec.id, 40.);
        let w = (ui.available_width() - 215.).max(80.);
        ui.allocate_ui_with_layout(eg::vec2(w, 40.), Layout::top_down(Align::Min), |ui| {
            ui.spacing_mut().item_spacing.y = 2.;
            ui.add(eg::Label::new(Text::new(name).size(16.).strong()).truncate())
                .on_hover_text(&spec.id);
            label(ui, detail);
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let activate = ui
                .add_enabled(
                    enabled,
                    Button::new(
                        Text::new(if pending { "Loading…" } else { "Load & chat" })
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
    if text.is_empty() {
        return;
    }
    for (j, part) in text.split("```").enumerate() {
        if part.trim().is_empty() {
            continue;
        }
        if j % 2 == 0 {
            ui.add(
                eg::Label::new(
                    Text::new(part.trim())
                        .size(16.)
                        .color(ui.visuals().strong_text_color()),
                )
                .wrap()
                .selectable(true),
            );
        } else {
            Frame::new()
                .inner_margin(10)
                .corner_radius(8)
                .fill(ui.visuals().extreme_bg_color)
                .show(ui, |ui| {
                    eg::ScrollArea::horizontal().id_salt(j).show(ui, |ui| {
                        ui.add(
                            eg::Label::new(Text::new(part.trim_end()).monospace())
                                .extend()
                                .selectable(true),
                        );
                    });
                });
        }
    }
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
                        profile(ui, &spec, false, true);
                        spec.id = "a long custom profile ".repeat(7);
                        profile(ui, &spec, true, false);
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
