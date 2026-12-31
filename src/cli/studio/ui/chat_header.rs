use super::*;

pub(super) struct Model {
    pub spec: Spec,
    pub device: String,
    pub phase: &'static str,
}

impl Model {
    pub fn direct_text_only(&self) -> bool {
        self.device == "NPU + CPU" && self.spec.task == Task::Chat
    }

    pub fn vision(&self) -> bool {
        !self.direct_text_only() && capabilities::vision(&self.spec)
    }

    pub fn thinking(&self) -> bool {
        !self.direct_text_only() && capabilities::thinking(&self.spec)
    }
}

// Keep custom profile IDs intact. Make common catalog filenames easier to scan.
pub(super) fn title_for(id: &str) -> String {
    if id == hub::GEMMA_12B_ID {
        return "Gemma 4 12B  ·  NPU".into();
    }
    if id == "Gemma-4-E2B-IT-NPU" {
        return "Gemma 4 E2B  ·  NPU".into();
    }
    if let Some(size) = id
        .strip_prefix("whisper-")
        .and_then(|s| s.strip_suffix("-fp16-ov"))
    {
        return format!("Whisper {}  ·  FP16", size.replace(".en", " English"));
    }
    if let Some(rest) = id
        .strip_prefix("gemma-4-")
        .or_else(|| id.strip_prefix("Gemma-4-"))
    {
        if let Some((size, quant)) = rest.split_once("-it-") {
            return format!("Gemma 4 {}  ·  {quant}", size.to_ascii_uppercase());
        }
    }
    id.to_string()
}

fn status(ui: &mut Ui, model: &Model, busy: bool) {
    let dark = ui.visuals().dark_mode;
    let (state, color) = match model.phase {
        "Sleeping" => (
            "Sleeping",
            if dark { SOFT } else { C::from_rgb(84, 95, 122) },
        ),
        "Ready" if !busy => ("Ready", if dark { MINT } else { C::from_rgb(0, 119, 86) }),
        phase => (
            if busy { "Generating" } else { phase },
            if dark {
                C::from_rgb(180, 172, 255)
            } else {
                ACC
            },
        ),
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.;
        ui.add_space(5.);
        if model.thinking() {
            capabilities::brain(ui);
        }
        if model.vision() {
            capabilities::eye(ui);
        }
        let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.), eg::Sense::hover());
        ui.painter().circle_filled(dot.center(), 4., color);
        ui.label(Text::new(state).size(13.).strong().color(color));
        let mut details = model.device.clone();
        #[cfg(windows)]
        if model.spec.gguf() {
            let n = model.spec.window().to_string();
            let mut value = String::new();
            for (i, c) in n.chars().enumerate() {
                if i > 0 && (n.len() - i) % 3 == 0 {
                    value.push(',');
                }
                value.push(c);
            }
            if !details.is_empty() {
                details.push_str("   ·   ");
            }
            details.push_str(&format!("{value} context"));
        }
        if !details.is_empty() {
            let muted = if dark { SOFT } else { C::from_rgb(84, 95, 122) };
            ui.add(
                eg::Label::new(Text::new(format!(" ·   {details}")).size(13.).color(muted))
                    .truncate(),
            )
            .on_hover_text(details);
        }
    });
}

pub(super) fn show(ui: &mut Ui, models: &[Model], selected: &mut String, busy: bool) -> bool {
    let Some(model) = models.iter().find(|m| m.spec.id == *selected) else {
        return false;
    };
    let mut reset = false;
    panel(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.;
            brand::show_sized(ui, &model.spec.path, selected, 46.);
            let width = (ui.available_width() - 132.).max(120.);
            ui.allocate_ui_with_layout(Vec2::new(width, 48.), Layout::top_down(Align::Min), |ui| {
                ui.spacing_mut().item_spacing.y = 2.;
                ui.spacing_mut().interact_size.y = 18.;
                ui.add_enabled_ui(!busy, |ui| {
                    ui.spacing_mut().button_padding = Vec2::new(5., 3.);
                    ui.spacing_mut().icon_spacing = 9.;
                    let dark = ui.visuals().dark_mode;
                    let hover = if dark {
                        C::from_rgb(51, 52, 80)
                    } else {
                        C::from_rgb(240, 239, 255)
                    };
                    let widgets = &mut ui.visuals_mut().widgets;
                    widgets.inactive.weak_bg_fill = C::TRANSPARENT;
                    widgets.inactive.bg_stroke = Stroke::NONE;
                    widgets.hovered.weak_bg_fill = hover;
                    widgets.hovered.bg_stroke = Stroke::NONE;
                    widgets.open.weak_bg_fill = hover;
                    eg::ComboBox::from_id_salt("conversation")
                        .width(0.)
                        .truncate()
                        .selected_text(Text::new(title_for(selected)).strong().size(18.))
                        .show_ui(ui, |ui| {
                            ui.set_max_width(width);
                            ui.spacing_mut().button_padding = Vec2::new(9., 7.);
                            for m in models {
                                let id = &m.spec.id;
                                ui.horizontal(|ui| {
                                    if m.vision() {
                                        capabilities::eye(ui);
                                    }
                                    if ui
                                        .selectable_value(selected, id.clone(), title_for(id))
                                        .on_hover_text(id)
                                        .clicked()
                                    {
                                        ui.close_menu();
                                    }
                                });
                            }
                        })
                        .response
                        .on_hover_text(format!("Switch model  ·  {}", model.spec.id));
                });
                status(ui, model, busy);
            });
            ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), 48.),
                Layout::right_to_left(Align::Center),
                |ui| {
                    reset = ui
                        .add_enabled(
                            !busy,
                            Button::new(
                                Text::new("+  New chat").color(C::WHITE).strong().size(14.),
                            )
                            .min_size(Vec2::new(114., 38.))
                            .fill(ACC)
                            .corner_radius(10),
                        )
                        .clicked();
                },
            );
        });
    });
    reset
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn responsive_header() {
        assert_eq!(title_for("gemma-4-12b-it-Q4_K_M"), "Gemma 4 12B  ·  Q4_K_M");
        assert_eq!(title_for("Personal assistant"), "Personal assistant");
        let ctx = eg::Context::default();
        for (width, dark, busy) in [
            (570., false, false),
            (870., true, true),
            (570., true, false),
        ] {
            ctx.set_visuals(if dark {
                eg::Visuals::dark()
            } else {
                eg::Visuals::light()
            });
            let mut spec = Spec::from_path("gemma-4-12b-it-Q4_K_M.gguf".into());
            if dark {
                spec.id = "A long custom name ".repeat(8);
            }
            let mut selected = spec.id.clone();
            let models = [Model {
                spec,
                device: "llama.cpp • CUDA".into(),
                phase: "Ready",
            }];
            let input = eg::RawInput {
                screen_rect: Some(eg::Rect::from_min_size(
                    eg::Pos2::ZERO,
                    eg::vec2(width, 190.),
                )),
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                eg::CentralPanel::default().show(ctx, |ui| {
                    ui.spacing_mut().interact_size.y = 30.;
                    ui.spacing_mut().button_padding = Vec2::new(13., 8.);
                    ui.spacing_mut().item_spacing = Vec2::new(10., 8.);
                    let available = ui.available_width();
                    let card = ui
                        .vertical(|ui| assert!(!show(ui, &models, &mut selected, busy)))
                        .response
                        .rect;
                    assert!(
                        card.width() <= available + 1. && card.height() <= 110.,
                        "{card:?}"
                    );
                });
            });
        }
    }
}
