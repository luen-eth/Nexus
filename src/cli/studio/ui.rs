use super::*;
use super::{manager::TASKS, telemetry::Sample};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use eframe::egui::{
    self as eg, Align, Button, Color32 as C, Frame, Layout, RichText as Text, Stroke, Ui, Vec2,
};
use std::sync::{atomic::Ordering, mpsc};

const ACC: C = C::from_rgb(96, 82, 225);
const MINT: C = C::from_rgb(62, 206, 171);
const NAV: C = C::from_rgb(19, 23, 43);
const SOFT: C = C::from_rgb(172, 181, 210);
mod audio;
mod capabilities;
mod chat_header;
mod chat_view;
mod download;
mod history;
mod images;
mod keys;
mod markdown;
mod updates;
const TABS: [&str; 7] = [
    "Dashboard",
    "Chat",
    "Models",
    "Server",
    "Audio",
    "Images",
    "Updates",
];
fn label(ui: &mut Ui, value: impl Into<String>) {
    ui.label(
        Text::new(value.into())
            .size(13.)
            .color(if ui.visuals().dark_mode {
                SOFT
            } else {
                C::from_rgb(84, 95, 122)
            }),
    );
}
fn primary(ui: &mut Ui, name: &str) -> bool {
    ui.add(
        Button::new(Text::new(name).color(C::WHITE).strong())
            .fill(ACC)
            .corner_radius(8),
    )
    .clicked()
}
fn panel(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    let dark = ui.visuals().dark_mode;
    Frame::new()
        .fill(if dark {
            C::from_rgb(28, 32, 45)
        } else {
            C::WHITE
        })
        .stroke(Stroke::new(
            1.0_f32,
            if dark {
                C::from_rgb(50, 55, 74)
            } else {
                C::from_rgb(224, 228, 238)
            },
        ))
        .corner_radius(14)
        .inner_margin(16)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            f(ui);
        });
    ui.add_space(7.);
}
fn right(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    ui.with_layout(Layout::right_to_left(Align::Center), f);
}
fn title(ui: &mut Ui, t: &str) {
    ui.label(Text::new(t).size(17.).strong());
}
fn gb(v: u64) -> String {
    format!("{:.1} GB", v as f64 / 1073741824.)
}
fn usage(value: Option<f32>, dark: bool) -> (String, C) {
    let Some(v) = value.filter(|v| v.is_finite()) else {
        return (
            "N/A".into(),
            if dark { SOFT } else { C::from_rgb(84, 95, 122) },
        );
    };
    let pct = v.clamp(0., 100.).round() as u8;
    let color = match (pct, dark) {
        (0..=49, false) => C::from_rgb(0, 111, 78),
        (0..=49, true) => MINT,
        (50..=79, false) => C::from_rgb(162, 75, 0),
        (50..=79, true) => C::from_rgb(255, 185, 82),
        (_, false) => C::from_rgb(190, 36, 53),
        (_, true) => C::from_rgb(255, 128, 139),
    };
    (format!("{pct}%"), color)
}

#[test]
fn usage_colors_follow_displayed_value() {
    for dark in [false, true] {
        let color = |n| usage(Some(n), dark).1;
        assert_ne!(color(49.), color(50.));
        assert_eq!(color(49.8), color(79.));
        assert_ne!(color(79.), color(80.));
        assert_eq!(usage(None, dark).0, "N/A");
    }
}

fn theme_button(ui: &mut Ui, dark: bool) -> bool {
    let hint = if dark {
        "Switch to light theme"
    } else {
        "Switch to dark theme"
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(36.), eg::Sense::click());
    response.widget_info(|| eg::WidgetInfo::labeled(eg::WidgetType::Button, true, hint));
    let bg = if response.hovered() || response.has_focus() {
        ACC
    } else {
        C::from_rgb(43, 49, 86)
    };
    let p = ui.painter();
    p.rect_filled(rect, 9, bg);
    let center = rect.center();
    if dark {
        let stroke = Stroke::new(1.7_f32, C::WHITE);
        p.circle_stroke(center, 4.5, stroke);
        for i in 0..8 {
            let ray = Vec2::angled(i as f32 * std::f32::consts::FRAC_PI_4);
            p.line_segment([center + ray * 7., center + ray * 10.], stroke);
        }
    } else {
        p.circle_filled(center, 8.5, C::WHITE);
        p.circle_filled(center + eg::vec2(4., -3.5), 7.5, bg);
    }
    response
        .on_hover_cursor(eg::CursorIcon::PointingHand)
        .on_hover_text(hint)
        .clicked()
}
fn history_index(len: usize, fraction: f32) -> Option<usize> {
    // The live edge is always on the right, even during the first minute.
    let age = ((1. - fraction.clamp(0., 1.)) * 59.).round() as usize;
    len.checked_sub(age + 1)
}
fn memory_text(used: u64, capacity: Option<u64>) -> String {
    match capacity.filter(|&total| total > 0) {
        Some(total) => format!(
            "{:.1}%   {} / {}",
            100. * used as f64 / total as f64,
            gb(used),
            gb(total)
        ),
        None => gb(used),
    }
}
fn draw_history(ui: &mut Ui, hist: &[Sample], chip: usize, capacity: Option<u64>, scale: u64) {
    let mac = cfg!(target_os = "macos");
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 112.), eg::Sense::hover());
    let painter = ui.painter();
    let rect = rect.shrink(2.);
    let selected = response
        .on_hover_cursor(eg::CursorIcon::Crosshair)
        .hover_pos()
        .and_then(|pos| history_index(hist.len(), (pos.x - rect.left()) / rect.width().max(1.)));
    let mut hover = None;
    for i in 0..=4 {
        let y = rect.top() + rect.height() * i as f32 / 4.;
        painter.hline(
            rect.x_range(),
            y,
            Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        );
    }
    let color = if ui.visuals().dark_mode {
        C::from_rgb(158, 147, 255)
    } else {
        ACC
    };
    let mut prev: Option<eg::Pos2> = None;
    let mut any = false;
    for (i, x) in hist.iter().enumerate() {
        let val = match chip {
            0 => Some(x.cpu),
            1 if mac => Some(100. * x.ram as f32 / x.total.max(1) as f32),
            2 if mac => Some(100. * x.process as f32 / x.total.max(1) as f32),
            1 => x.gpu,
            2 => x.npu,
            _ => match chip {
                3 => Some(x.ram),
                4 => x.vram,
                _ => x.shared,
            }
            .map(|b| {
                let total = match chip {
                    3 => x.total,
                    4 if capacity.is_some() => x.vram_total.unwrap_or(scale),
                    _ => scale,
                };
                100. * b as f32 / total.max(1) as f32
            }),
        };
        if let Some(pct) = val {
            any = true;
            let p = eg::pos2(
                rect.right() - rect.width() * (hist.len() - 1 - i) as f32 / 59.,
                rect.bottom() - rect.height() * pct.clamp(0., 100.) / 100.,
            );
            if selected == Some(i) {
                let value = match chip {
                    1 if mac => memory_text(x.ram, Some(x.total)),
                    2 if mac => memory_text(x.process, Some(x.total)),
                    3 => memory_text(x.ram, Some(x.total)),
                    4 => memory_text(x.vram.unwrap(), x.vram_total),
                    5 => memory_text(x.shared.unwrap(), None),
                    _ => format!("{pct:.1}%"),
                };
                let age = hist.len() - 1 - i;
                let time = if age == 0 {
                    "Now".into()
                } else {
                    format!("{age}s ago")
                };
                hover = Some((p, format!("{time}    {value}")));
            }
            if let Some(q) = prev {
                painter.add(eg::Shape::convex_polygon(
                    vec![
                        q,
                        p,
                        eg::pos2(p.x, rect.bottom()),
                        eg::pos2(q.x, rect.bottom()),
                    ],
                    color.gamma_multiply(0.12),
                    Stroke::NONE,
                ));
                painter.line_segment([q, p], Stroke::new(2.2_f32, color));
            }
            prev = Some(p);
        } else {
            prev = None;
        }
    }
    if let Some(p) = prev {
        painter.circle_filled(p, 3., color);
    } else if !any {
        painter.text(
            rect.center(),
            eg::Align2::CENTER_CENTER,
            "Counter unavailable",
            eg::FontId::proportional(14.),
            ui.visuals().text_color(),
        );
    }
    if let Some((p, text)) = hover {
        painter.vline(p.x, rect.y_range(), Stroke::new(1.0_f32, color));
        painter.circle_filled(p, 5., color);
        painter.circle_filled(p, 2.5, C::WHITE);
        let galley = painter.layout_no_wrap(text, eg::FontId::proportional(14.), C::WHITE);
        let size = galley.size() + eg::vec2(20., 12.);
        let x = if p.x + size.x + 10. <= rect.right() {
            p.x + 10.
        } else {
            p.x - size.x - 10.
        };
        let y = if p.y < rect.center().y {
            rect.bottom() - size.y - 4.
        } else {
            rect.top() + 4.
        };
        let box_rect = eg::Rect::from_min_size(eg::pos2(x.max(rect.left()), y), size);
        painter.rect_filled(box_rect, 7., NAV);
        painter.galley(box_rect.min + eg::vec2(10., 6.), galley, C::WHITE);
    }
}

// A single click target owns the entire card, including the text and percentage.
fn metric_cards(
    ui: &mut Ui,
    data: &[(&str, Option<f32>, String); 3],
    chip: &mut usize,
    dark: bool,
) {
    ui.columns(3, |cols| {
        for (i, col) in cols.iter_mut().enumerate() {
            let (name, value, detail) = &data[i];
            let (rect, _) =
                col.allocate_exact_size(Vec2::new(col.available_width(), 84.), eg::Sense::hover());
            let response = col
                .interact(rect, ui_metric_id(col, i), eg::Sense::click())
                .on_hover_cursor(eg::CursorIcon::PointingHand);
            if response.clicked() {
                *chip = i;
                col.ctx().request_repaint();
            }
            let selected = *chip == i;
            response.widget_info(|| {
                eg::WidgetInfo::selected(eg::WidgetType::SelectableLabel, true, selected, *name)
            });
            let fill = match (selected, dark) {
                (true, true) => C::from_rgb(46, 42, 82),
                (true, false) => C::from_rgb(235, 233, 255),
                (false, true) => C::from_rgb(28, 32, 45),
                _ => C::WHITE,
            };
            let border = if selected || response.hovered() || response.has_focus() {
                ACC
            } else {
                col.visuals().widgets.noninteractive.bg_stroke.color
            };
            let pen = col.painter().with_clip_rect(rect);
            pen.rect(
                rect,
                13,
                fill,
                Stroke::new(if selected { 1.5_f32 } else { 1.0_f32 }, border),
                eg::StrokeKind::Inside,
            );
            let inset = rect.shrink(15.);
            let (number, color) = usage(*value, dark);
            pen.text(
                inset.left_top() + eg::vec2(0., 14.),
                eg::Align2::LEFT_CENTER,
                *name,
                eg::FontId::proportional(14.),
                col.visuals().strong_text_color(),
            );
            pen.text(
                inset.right_top() + eg::vec2(0., 14.),
                eg::Align2::RIGHT_CENTER,
                number,
                eg::FontId::proportional(23.),
                color,
            );
            pen.text(
                inset.left_bottom(),
                eg::Align2::LEFT_BOTTOM,
                detail,
                eg::FontId::proportional(13.),
                if dark { SOFT } else { C::from_rgb(84, 95, 122) },
            );
        }
    });
}
fn ui_metric_id(col: &Ui, i: usize) -> eg::Id {
    col.make_persistent_id(("hardware-card", i))
}

#[cfg(test)]
mod history_tests {
    use super::*;
    #[test]
    fn full_card_clicks_switch_history_and_stay_selected() {
        let ctx = eg::Context::default();
        let mut chip = 5;
        let data = [
            ("CPU", Some(24.), "RAM".into()),
            ("GPU", Some(4.), "VRAM".into()),
            ("NPU", Some(0.), "Shared".into()),
        ];
        let mut frame = |events| {
            let input = eg::RawInput {
                screen_rect: Some(eg::Rect::from_min_size(
                    eg::Pos2::ZERO,
                    eg::vec2(920., 140.),
                )),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                eg::CentralPanel::default()
                    .show(ctx, |ui| metric_cards(ui, &data, &mut chip, false));
            });
            chip
        };
        frame(vec![]);
        for (expected, x, y) in [
            (0, 30., 34.),
            (1, 580., 38.),
            (2, 660., 71.),
            (1, 440., 54.),
            (0, 275., 34.),
        ] {
            let pos = eg::pos2(x, y);
            for pressed in [true, false] {
                frame(vec![
                    eg::Event::PointerMoved(pos),
                    eg::Event::PointerButton {
                        pos,
                        button: eg::PointerButton::Primary,
                        pressed,
                        modifiers: eg::Modifiers::NONE,
                    },
                ]);
            }
            assert_eq!(frame(vec![]), expected);
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "Requires a Windows GPU with dedicated VRAM and active PDH counters"]
    fn live_windows_memory_counters() {
        let history = super::super::telemetry::monitor();
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(100));
            let samples = history.lock().unwrap();
            if let Some(s) = samples
                .last()
                .filter(|s| s.vram.is_some() && s.vram_total.is_some())
            {
                assert!(s.total > 0 && s.ram <= s.total);
                assert!(s.vram_total.unwrap() > 0);
                println!(
                    "RAM {}   VRAM {}",
                    memory_text(s.ram, Some(s.total)),
                    memory_text(s.vram.unwrap(), s.vram_total)
                );
                return;
            }
        }
        panic!("No DXGI capacity matched a dedicated GPU usage counter");
    }
    #[test]
    fn pointer_scrubs_memory_samples_in_egui() {
        let gib = 1 << 30;
        let history: Vec<_> = (0..60)
            .map(|i| Sample {
                ram: if i < 30 { 4 * gib } else { 6 * gib },
                total: 16 * gib,
                vram: Some(3 * gib),
                vram_total: Some(8 * gib),
                ..Default::default()
            })
            .collect();
        let ctx = eg::Context::default();
        let frame = |x, chip, total| {
            let input = eg::RawInput {
                screen_rect: Some(eg::Rect::from_min_size(
                    eg::Pos2::ZERO,
                    eg::vec2(610., 200.),
                )),
                events: vec![eg::Event::PointerMoved(eg::pos2(x, 50.))],
                ..Default::default()
            };
            ctx.run(input, |ctx| {
                eg::CentralPanel::default().show(ctx, |ui| {
                    draw_history(ui, &history, chip, Some(total), total);
                });
            })
            .shapes
            .into_iter()
            .filter_map(|item| {
                if let eg::Shape::Text(text) = item.shape {
                    Some(text.galley.text().to_owned())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
        };
        let _ = frame(10., 3, 16 * gib);
        assert!(frame(10., 3, 16 * gib).contains("59s ago    25.0%"));
        assert!(frame(600., 3, 16 * gib).contains("Now    37.5%"));
        assert!(frame(210., 4, 8 * gib).contains("39s ago    37.5%   3.0 GB / 8.0 GB"));
        assert!(frame(0., 4, 8 * gib).is_empty());
    }
    #[test]
    fn hover_tracks_the_live_edge_and_skips_empty_history() {
        assert_eq!(history_index(0, 1.), None);
        assert_eq!(history_index(60, 0.), Some(0));
        assert_eq!(history_index(60, 1.), Some(59));
        assert_eq!(history_index(6, 0.), None);
        assert_eq!(history_index(6, 1. - 5.2 / 59.), Some(0));
        assert_eq!(history_index(6, 1. - 1.8 / 59.), Some(3));
    }
    #[test]
    fn memory_percentage_requires_a_real_capacity() {
        let gib = 1 << 30;
        assert_eq!(
            memory_text(3 * gib, Some(8 * gib)),
            "37.5%   3.0 GB / 8.0 GB"
        );
        assert_eq!(memory_text(gib, Some(0)), "1.0 GB");
        assert_eq!(memory_text(gib, None), "1.0 GB");
    }
}
fn display_name(repo: &str, choice: &str) -> String {
    if repo.eq_ignore_ascii_case(hub::GEMMA_12B) {
        return chat_header::title_for(hub::GEMMA_12B_ID);
    }
    if repo.eq_ignore_ascii_case("OpenVINO/gemma-4-E2B-it-int4-cw-ov") {
        return chat_header::title_for("Gemma-4-E2B-IT-NPU");
    }
    let raw = choice
        .strip_suffix(".gguf")
        .unwrap_or_else(|| repo.rsplit('/').next().unwrap_or(repo));
    chat_header::title_for(raw)
}
fn phase_label(s: &manager::Status) -> String {
    if let ("Loading", Some(progress)) = (s.phase, &s.loading) {
        format!("Loading {}%", progress.percent())
    } else {
        s.phase.to_owned()
    }
}

fn loading_row(ui: &mut Ui, s: &manager::Status) {
    ui.ctx().request_repaint_after(Duration::from_millis(100));
    if let Some(progress) = &s.loading {
        let fraction = f32::from(progress.percent()) / 100.;
        let bar = eg::ProgressBar::new(fraction)
            .desired_width(132.)
            .desired_height(6.)
            .fill(if ui.visuals().dark_mode { MINT } else { ACC });
        let detail = if progress.bytes {
            format!(
                "{} / {} of projection weights",
                gb(progress.completed),
                gb(progress.total)
            )
        } else {
            format!(
                "{} of {} setup steps complete",
                progress.completed, progress.total
            )
        };
        ui.add(bar).on_hover_text(detail);
        label(ui, &progress.stage);
    } else {
        ui.spinner();
        label(ui, "Starting runtime");
    }
}

fn execution(preferred: &str, actual: &str) -> String {
    if actual.is_empty() {
        format!("Preferred {preferred} · Runtime pending")
    } else if preferred.eq_ignore_ascii_case(actual) || preferred == "Auto" {
        format!("Running on {actual}")
    } else {
        format!("Preferred {preferred} · Running on {actual}")
    }
}
fn clean(text: &str) -> String {
    let mut out = text.to_owned();
    for name in ["NEXUS_API_KEY", "NEXUS_ADMIN_KEY", "USERPROFILE", "HOME"] {
        if let Ok(value) = std::env::var(name) {
            if value.len() > 2 {
                out = out.replace(&value, "[private]");
            }
        }
    }
    out.lines()
        .map(|line| {
            let lower = line.to_ascii_lowercase();
            if [
                "bearer ",
                "authorization",
                "api_key",
                "api-key",
                "password",
                "token=",
                "private key",
                "nx_",
                "nxs_",
                "sk-",
            ]
            .iter()
            .any(|k| lower.contains(k))
            {
                "[sensitive details removed]"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}
fn short(v: &str) -> String {
    v.chars().take(360).collect()
}
#[cfg(test)]
mod workspace_tests {
    use super::*;
    #[test]
    fn loading_percent_is_per_model_and_stops_before_ready() {
        let mut status = manager::Status {
            phase: "Loading",
            loading: Some(nexus_npu::LoadProgress {
                stage: "Preparing weights".into(),
                completed: 2_520_000_000,
                total: 6_000_000_000,
                bytes: true,
            }),
            ..Default::default()
        };
        assert_eq!(phase_label(&status), "Loading 42%");
        let mut other = status.clone();
        other.loading.as_mut().unwrap().completed = 0;
        assert_eq!(phase_label(&other), "Loading 0%");
        assert_eq!(phase_label(&status), "Loading 42%");
        status.loading.as_mut().unwrap().completed = 6_000_000_000;
        assert_eq!(phase_label(&status), "Loading 99%");
        status.phase = "Ready";
        assert_eq!(phase_label(&status), "Ready");
        status.phase = "Failed";
        assert_eq!(phase_label(&status), "Failed");
    }

    #[test]
    fn switch_restores_drafts_and_turns() {
        let mut saved = History::default();
        let mut a = Conversation {
            input: "draft".into(),
            messages: vec![
                ("user".into(), "one".into(), None),
                ("assistant".into(), "two".into(), Some(42.)),
            ],
            endings: vec![Finish::Limit],
            ..Default::default()
        };
        saved.switch(&mut a, "a", "b");
        assert!(a.input.is_empty() && a.messages.is_empty());
        a.input = "second".into();
        saved.switch(&mut a, "b", "a");
        assert_eq!(a.input, "draft");
        assert_eq!(a.messages[1].2, Some(42.));
        assert_eq!(a.endings, [Finish::Limit]);
        saved.switch(&mut a, "a", "b");
        assert_eq!(a.input, "second");
    }
    #[test]
    fn response_outcomes() {
        assert_eq!(
            finish(&json!({"finish_reason":"length"}), false),
            Finish::Limit
        );
        assert_eq!(
            finish(&json!({"tokens":512,"finish_reason":"stop"}), false),
            Finish::Complete
        );
        assert_eq!(finish(&json!({"tokens":512}), false), Finish::Limit);
        assert_eq!(
            finish(&json!({"finish_reason":"length"}), true),
            Finish::Stopped
        );
    }
    #[test]
    fn device_is_not_guessed() {
        assert!(!execution("NPU", "").contains("Running"));
        assert_eq!(execution("NPU", "NPU").matches("NPU").count(), 1);
        assert_eq!(execution("NPU", "CPU"), "Preferred NPU · Running on CPU");
    }
    #[test]
    fn error_popups_preserve_detail_without_credentials() {
        let msg = format!(
            "{}\nAuthorization: Bearer example\nlast line",
            "x".repeat(400)
        );
        assert!(!clean(&msg).contains("example"));
        assert!(clean(&msg).ends_with("last line"));
    }
    #[test]
    fn catalog_titles_follow_chat() {
        assert_eq!(
            display_name(hub::GEMMA_12B, "OpenVINO package"),
            "Gemma 4 12B  ·  NPU"
        );
        assert!(capabilities::visual_repo(hub::GEMMA_12B));
        assert_eq!(
            display_name("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf"),
            "Gemma 4 12B  ·  Q4_K_M"
        );
    }
}
enum Discovery {
    Results(Vec<hub::Entry>),
    Files(hub::Package),
}
enum Event {
    ChatModel(Result<Option<String>, String>),
    Started,
    Error(String),
    Managed,
    Trial(String, String),
    Retried,
    Discovery(u64, Result<Discovery, String>),
    Audio(Result<String, String>),
    Progress(String, String, u64, bool, Instant),
    Imported(String, Result<hub::Installed, String>),
    Token(String),
    Answer(String, Option<f64>, Finish),
    Stopped(Option<String>),
}
fn take_submit(events: &mut Vec<eg::Event>) -> bool {
    let mut send = false;
    events.retain(|e|{
 if matches!(e,eg::Event::Key{key:eg::Key::Enter,pressed:true,modifiers,..} if modifiers.is_none()){
 send=true;false
 }else{true}
 });
    send
}
#[test]
fn shift_enter_is_not_submit() {
    let key = |modifiers| eg::Event::Key {
        key: eg::Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    };
    let mut events = vec![key(eg::Modifiers::SHIFT)];
    assert!(!take_submit(&mut events));
    events.push(key(eg::Modifiers::NONE));
    assert!(take_submit(&mut events));
    assert_eq!(events.len(), 1);
}
type Messages = Vec<(String, String, Option<f64>)>;
#[derive(PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
enum Finish {
    Complete,
    Limit,
    Stopped,
    Failed,
}
fn finish(v: &Value, stopped: bool) -> Finish {
    if stopped {
        Finish::Stopped
    } else if v["finish_reason"] == "length"
        || (v["finish_reason"].is_null() && v["tokens"].as_u64().unwrap_or(0) >= 512)
    {
        Finish::Limit
    } else {
        Finish::Complete
    }
}
use history::{Conversation, History};
struct App {
    logo: eg::TextureHandle,
    db: Arc<Manager>,
    updates: updates::Updates,
    picking_chat: bool,
    chat_transition: bool,
    tab: usize,
    chip: usize,
    dark: bool,
    tx: mpsc::Sender<Event>,
    rx: mpsc::Receiver<Event>,
    error_popup: String,
    trial_result: Option<(String, String)>,
    retried: Option<(String, usize)>,
    downloads: Vec<download::Download>,
    inventory: Option<(Instant, Vec<hub::Downloaded>)>,
    #[cfg(windows)]
    limits: llama::Limits,
    images: images::Images,
    audio: audio::Audio,
    request: u64,
    searching: bool,
    selected_file: String,
    search: String,
    results: Option<Vec<hub::Entry>>,
    device: hub::Device,
    category: hub::Category,
    package: Option<hub::Package>,
    edit: Option<Spec>,
    trial: Option<(Arc<Slot>, String, Option<PathBuf>)>,
    selection: String,
    conversation: Conversation,
    history: History,
    section: usize,
    copied: Option<(&'static str, Instant)>,
    installed: Option<hub::Installed>,
    #[cfg(windows)]
    estimates: llama::Estimates,
    busy: bool,
    cancel: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<Sample>>>,
    access: keys::KeyPanel,
    config: api::Server,
    lan: bool,
    addr: String,
    custom: bool,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: tokio::runtime::Handle,
    online: bool,
}
impl App {
    fn new(db: Arc<Manager>, config: api::Server, logo: eg::TextureHandle) -> Self {
        let (tx, rx) = mpsc::channel();
        let m = db.clone();
        std::thread::spawn(move || {
            m.probe();
        });
        let (history, selection, conversation) = History::resume(&db.home);
        let updates = updates::Updates::open(&db.home);
        #[cfg(windows)]
        let updates = updates.with_driver_check();
        Self {
            logo,
            history,
            updates,
            db,
            picking_chat: false,
            chat_transition: false,
            tab: 0,
            chip: if cfg!(target_os = "macos") { 0 } else { 2 },
            dark: false,
            tx,
            rx,
            error_popup: String::new(),
            trial_result: None,
            retried: None,
            downloads: vec![],
            inventory: None,
            #[cfg(windows)]
            limits: Default::default(),
            images: Default::default(),
            audio: audio::Audio::default(),
            request: 0,
            searching: false,
            selected_file: String::new(),
            search: String::new(),
            results: None,
            device: hub::Device::Gpu,
            category: hub::Category::All,
            package: None,
            edit: None,
            trial: None,
            selection,
            conversation,

            section: 0,
            copied: None,
            installed: None,
            #[cfg(windows)]
            estimates: Default::default(),

            busy: false,
            cancel: Arc::new(AtomicBool::new(false)),
            samples: telemetry::monitor(),
            lan: config.lan.is_some(),
            addr: config
                .lan
                .map(|a| a.to_string())
                .unwrap_or_else(|| "192.168.1.10:8443".into()),
            custom: config.cert.is_some(),
            access: Default::default(),
            config,
            stop: None,
            thread: tokio::runtime::Handle::current(),
            online: false,
        }
    }
    fn job(&mut self, f: impl FnOnce(Arc<Manager>) -> Result<Event> + Send + 'static) {
        self.error_popup.clear();
        let tx = self.tx.clone();
        let db = self.db.clone();
        std::thread::spawn(move || {
            let _ = tx.send(f(db).unwrap_or_else(|e| Event::Error(clean(&format!("{e:#}")))));
        });
    }
    fn manage(&mut self, slot: Arc<Slot>, load: bool) {
        self.job(move |m| {
            if load {
                m.load(&slot)?
            } else {
                slot.unload(true)
            }
            Ok(Event::Managed)
        })
    }
    fn hardware(&mut self, ui: &mut Ui) {
        let hist = self.samples.lock().unwrap().clone();
        let Some(s) = hist.last().copied() else {
            panel(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    label(ui, "Waiting for the first hardware sample…");
                });
            });
            return;
        };
        let mac = cfg!(target_os = "macos");
        let data = if mac {
            [
                ("CPU", Some(s.cpu), std::env::consts::ARCH.into()),
                (
                    "RAM",
                    Some(100. * s.ram as f32 / s.total.max(1) as f32),
                    format!("{} / {}", gb(s.ram), gb(s.total)),
                ),
                (
                    "Nexus",
                    Some(100. * s.process as f32 / s.total.max(1) as f32),
                    format!("{} process memory", gb(s.process)),
                ),
            ]
        } else {
            [
                (
                    "CPU",
                    Some(s.cpu),
                    format!("{} / {} RAM", gb(s.ram), gb(s.total)),
                ),
                (
                    "GPU",
                    s.gpu,
                    s.vram
                        .map(|b| format!("{} VRAM", gb(b)))
                        .unwrap_or("VRAM unavailable".into()),
                ),
                (
                    "NPU",
                    s.npu,
                    s.shared
                        .map(|b| format!("{} shared", gb(b)))
                        .unwrap_or("Memory unavailable".into()),
                ),
            ]
        };
        metric_cards(ui, &data, &mut self.chip, self.dark);
        ui.add_space(8.);
        panel(ui, |ui| {
            let chip = self.chip;
            let memory = chip >= 3;
            let capacity = match chip {
                3 => Some(s.total),
                4 => s.vram_total,
                _ => None,
            }
            .filter(|&v| v > 0);
            let scale = capacity.unwrap_or_else(|| {
                hist.iter()
                    .filter_map(|x| if chip == 4 { x.vram } else { x.shared })
                    .max()
                    .unwrap_or(0)
            });
            let name = if memory {
                ["System RAM", "Dedicated GPU memory", "NPU shared memory"][self.chip - 3]
                    .to_string()
            } else {
                self.db
                    .devices
                    .try_lock()
                    .ok()
                    .and_then(|d| d[data[self.chip].0]["name"].as_str().map(str::to_owned))
                    .unwrap_or_else(|| data[self.chip].0.into())
            };
            ui.horizontal_wrapped(|ui| {
                title(ui, &name);
                label(ui, "60 s");
                if memory && scale > 0 {
                    label(
                        ui,
                        format!(
                            "{} {}",
                            gb(scale),
                            if capacity.is_some() { "total" } else { "peak" }
                        ),
                    );
                }
            });
            if !mac {
                ui.horizontal_wrapped(|ui| {
                    for (i, id) in [(3, "RAM"), (4, "VRAM"), (5, "NPU Shared")] {
                        let mut b = Button::new(id).corner_radius(8);
                        if i == chip {
                            b = Button::new(Text::new(id).color(C::WHITE))
                                .fill(ACC)
                                .corner_radius(8);
                        }
                        if ui.add(b).clicked() {
                            self.chip = i;
                        }
                    }
                });
            }
            let available = |x: &Sample| match chip {
                1 if !mac => x.gpu.is_some(),
                2 if !mac => x.npu.is_some(),
                4 => x.vram.is_some(),
                5 => x.shared.is_some(),
                _ => true,
            };
            if !available(&s) {
                label(
                    ui,
                    if hist.iter().any(available) || s.read_failed {
                        "Sample interrupted · retrying automatically"
                    } else {
                        "No counter reported by the driver · checking automatically"
                    },
                );
            }
            if hist.iter().any(available) {
                draw_history(ui, &hist, chip, capacity, scale);
            }
            ui.horizontal(|ui| {
                label(ui, format!("Nexus process   {} RAM", gb(s.process)));
                right(ui, |ui| label(ui, "Now"));
            });
        });
    }
    fn list(&mut self, ui: &mut Ui, all: bool) {
        let slots = self
            .db
            .list()
            .into_iter()
            .filter(|s| {
                if all {
                    self.device
                        .matches(hub::Device::for_path(&s.spec.lock().unwrap().path))
                } else {
                    s.ready() || s.status.lock().unwrap().phase == "Loading"
                }
            })
            .collect::<Vec<_>>();
        panel(ui, |ui| {
            ui.horizontal(|ui| {
                title(
                    ui,
                    &format!(
                        "{}    {}",
                        if all {
                            "Local library"
                        } else {
                            "Active models"
                        },
                        slots.len()
                    ),
                );
                if !all {
                    right(ui, |ui| {
                        if ui.button("Manage models").clicked() {
                            self.section = 2;
                            self.tab = 2
                        }
                    });
                }
            });
            if slots.is_empty() {
                ui.add_space(14.);
                ui.vertical_centered(|ui| {
                    ui.label(
                        Text::new(if all {
                            "No profiles yet · Choose a model in Discover"
                        } else {
                            "No models loaded"
                        })
                        .size(17.)
                        .strong(),
                    );
                    if !all {
                        label(
                            ui,
                            "Load a local model or explore the catalog to get started.",
                        );
                        if primary(ui, "Browse models") {
                            self.section = 0;
                            self.tab = 2
                        }
                    }
                });
                ui.add_space(14.);
            }
            for slot in slots {
                let v = slot.spec.lock().unwrap().clone();
                let s = slot.status.lock().unwrap().clone();
                let q = slot
                    .pending
                    .load(Ordering::SeqCst)
                    .saturating_sub((s.phase == "Running") as usize);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    brand::show(ui, &v.path, &v.id);
                    if capabilities::vision(&v) {
                        capabilities::eye(ui);
                    }
                    let width = (ui.available_width() - if all { 240. } else { 185. }).max(90.);
                    ui.allocate_ui_with_layout(
                        Vec2::new(width, 38.),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.add(
                                eg::Label::new(Text::new(chat_header::title_for(&v.id)).strong())
                                    .truncate(),
                            )
                            .on_hover_text(&v.id);
                            let device = if s.phase == "Loading" {
                                format!("Preferred {}", v.backend)
                            } else {
                                execution(
                                    &v.backend,
                                    if s.phase == "Unloaded" { "" } else { &s.actual },
                                )
                            };
                            label(ui, format!("{}   ·   {}", phase_label(&s), device));
                        },
                    );
                    right(ui, |ui| {
                        if slot.ready() {
                            if ui.button("Unload").clicked() {
                                self.manage(slot.clone(), false)
                            }
                            if ui.button("Reload").clicked() {
                                self.manage(slot.clone(), true)
                            }
                            if all && ui.button("Try").clicked() {
                                if matches!(v.task, Task::Chat | Task::Vlm) {
                                    if !self.busy {
                                        self.tab = 1;
                                        self.picking_chat = false;

                                        self.history.switch(
                                            &mut self.conversation,
                                            &self.selection,
                                            &v.id,
                                        );
                                        self.selection = v.id.clone();
                                    }
                                } else {
                                    if matches!(v.task, Task::Detect | Task::Image) {
                                        self.images.select(v.task, v.id.clone());
                                        self.tab = 5;
                                    } else if matches!(v.task, Task::Whisper | Task::Speech) {
                                        if !self.audio.running {
                                            self.audio.open_file(v.id.clone());
                                            self.audio.output.clear();
                                            self.tab = 4;
                                        }
                                    } else {
                                        self.trial = Some((slot.clone(), String::new(), None));
                                    }
                                }
                            }
                        } else if s.phase != "Loading" {
                            if primary(ui, "Load") {
                                self.manage(slot.clone(), true)
                            }
                            if ui.button("Edit").clicked() {
                                self.installed = None;
                                self.edit = Some(v.clone());
                            }
                        }
                    });
                });
                #[cfg(windows)]
                if all && v.gguf() {
                    label(
                        ui,
                        format!("Context {}  •  {}", v.window(), self.estimates.get(&v)),
                    );
                }
                let idle = if s.phase == "Ready" {
                    manager::remaining(v.idle, s.last.elapsed().as_secs())
                        .map(|n| format!("Idle unload {:02}:{:02}", n / 60, n % 60))
                        .unwrap_or_else(|| "Keep loaded".into())
                } else {
                    String::new()
                };
                let speed = if s.speed > 0. {
                    format!("{:.1} tok/s    ", s.speed)
                } else if s.latency > 0. {
                    format!("{:.2} req/s    ", 1000. / s.latency)
                } else {
                    String::new()
                };
                let validation = if s.verified
                    && (s.actual == "NPU" || s.actual.starts_with("NPU."))
                    && matches!(v.task, Task::Tensor | Task::Detect)
                {
                    "Verified on NPU"
                } else if s.verified {
                    "Output received"
                } else {
                    ""
                };
                ui.push_id(&v.id, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if s.phase == "Loading" {
                            loading_row(ui, &s);
                        } else {
                            label(ui, format!("{:?}   ·   {speed}{:.0} ms", v.task, s.latency));
                        }
                        ui.menu_button("Details", |ui| {
                            label(ui, format!("{q} queued   ·   {} requests", s.calls));
                            label(ui, &idle);
                            label(ui, validation);
                        });
                    });
                });
                if !s.error.is_empty() {
                    let error = clean(&s.error);
                    ui.push_id((&v.id, "error"), |ui| {
                        ui.colored_label(ui.visuals().error_fg_color, short(&error));
                        ui.collapsing("Error details", |ui| {
                            if ui.small_button("Copy details").clicked() {
                                ui.ctx().copy_text(error.clone());
                            }
                            ui.add(eg::Label::new(error).wrap().selectable(true));
                        });
                    });
                }
            }
        });
    }
    fn trial(&mut self, ui: &mut Ui) {
        let Some((slot, mut prompt, mut file)) = self.trial.take() else {
            return;
        };
        let spec = slot.spec.lock().unwrap().clone();
        if !slot.ready() {
            return;
        }
        let mut open = true;
        panel(ui, |ui| {
            title(ui, &format!("Run {} locally", spec.id));
            let task = spec.task;
            let filter = match task {
                Task::Detect | Task::Vlm => Some(("Image", vec!["jpg", "jpeg", "png"])),
                Task::Whisper => Some(("PCM16 WAV", vec!["wav"])),
                Task::Tensor => Some(("JSON inputs", vec!["json"])),
                _ => None,
            };
            let needs_file = filter.is_some();
            if let Some((title, ext)) = filter {
                ui.horizontal_wrapped(|ui| {
                    if ui.button(format!("Choose {title}")).clicked() {
                        file = rfd::FileDialog::new().add_filter(title, &ext).pick_file()
                    }
                    if let Some(p) = &file {
                        label(ui, p.file_name().unwrap_or_default().to_string_lossy())
                    }
                });
            }
            let text = matches!(
                task,
                Task::Embedding | Task::Image | Task::Speech | Task::Vlm
            );
            if let Some((model, result)) = &self.trial_result {
                if model == &spec.id {
                    ui.label(result);
                }
            }
            if text {
                ui.add(
                    eg::TextEdit::singleline(&mut prompt)
                        .desired_width(f32::INFINITY)
                        .hint_text("Enter text or a prompt"),
                );
            }
            ui.horizontal(|ui| {
                if primary(ui, "Run") {
                    if (needs_file && file.is_none()) || (text && prompt.trim().is_empty()) {
                        self.error_popup = "Provide the required input first".into();
                        return;
                    }
                    let ext = match task {
                        Task::Image => Some("png"),
                        Task::Speech => Some("wav"),
                        Task::Tensor | Task::Embedding | Task::Detect => Some("json"),
                        _ => None,
                    };
                    let dest = if let Some(ext) = ext {
                        let Some(output) = rfd::FileDialog::new()
                            .set_file_name(format!("result.{ext}"))
                            .save_file()
                        else {
                            return;
                        };
                        Some(output)
                    } else {
                        None
                    };
                    let slot = slot.clone();
                    let file = file.clone();
                    let prompt = prompt.clone();
                    self.trial_result = None;
                    let model = spec.id.clone();
                    self.job(move |db| {
                        let mut input = json!({"input":prompt,"prompt":prompt});
                        if let Some(p) = file {
                            ensure!(
                                fs::metadata(&p)?.len() <= 32 * 1024 * 1024,
                                "Input exceeds 32 MiB"
                            );
                            let bytes = fs::read(p)?;
                            if task == Task::Tensor {
                                input = serde_json::from_slice(&bytes)?
                            } else {
                                input[if task == Task::Whisper {
                                    "audio"
                                } else {
                                    "image"
                                }] = json!(STANDARD.encode(bytes));
                            }
                        }
                        let output = db.infer(&slot, input, |_| true)?;
                        if let Some(p) = dest {
                            let bytes = match task {
                                Task::Image | Task::Speech => STANDARD.decode(
                                    output[if task == Task::Speech {
                                        "audio"
                                    } else {
                                        "image"
                                    }]
                                    .as_str()
                                    .context("Missing output")?,
                                )?,
                                _ => serde_json::to_vec_pretty(&output)?,
                            };
                            fs::write(&p, bytes)?;
                            Ok(Event::Trial(model, format!("Saved {}", p.display())))
                        } else {
                            Ok(Event::Trial(
                                model,
                                output["text"].as_str().unwrap_or_default().into(),
                            ))
                        }
                    });
                }
                if ui.button("Close").clicked() {
                    open = false
                }
            });
        });
        if open {
            self.trial = Some((slot, prompt, file));
        }
    }
    fn discover(&mut self, query: String) {
        self.section = 0;
        self.edit = None;
        self.installed = None;
        self.request += 1;
        self.searching = true;
        let id = self.request;
        self.package = None;
        let device = self.device;
        let repo = hub::repository(&query);
        if repo.is_none() {
            self.results = Some(vec![]);
        }
        self.job(move |_| {
            let result = match repo {
                Some(repo) => hub::inspect(&repo).map(Discovery::Files),
                None => hub::search(&query, device).map(Discovery::Results),
            };
            Ok(Event::Discovery(id, result.map_err(|e| e.to_string())))
        });
    }
    fn install_package(&mut self, p: hub::Package, choice: String) {
        let tx = self.tx.clone();
        self.downloads.push(download::Download::new(
            p.repo.clone(),
            choice.clone(),
            p.size(&choice).unwrap_or(0),
        ));
        self.job(move |m| {
            let mut last = Instant::now();
            let mut current = String::new();
            let result = p.install(&m.home.join("models"), &choice, |file, done, cached| {
                let now = Instant::now();
                if file != current || now.duration_since(last).as_millis() >= 250 {
                    current = file.to_owned();
                    let _ = tx.send(Event::Progress(
                        p.repo.clone(),
                        current.clone(),
                        done,
                        cached,
                        now,
                    ));
                    last = now;
                }
            });
            Ok(Event::Imported(
                p.repo,
                result.map_err(|e| clean(&format!("{e:#}"))),
            ))
        });
    }
    fn downloaded_models(&mut self, ui: &mut Ui) {
        if self
            .inventory
            .as_ref()
            .is_none_or(|(t, _)| t.elapsed() > Duration::from_secs(5))
        {
            let mut rows = hub::downloaded(&self.db.home.join("models"));
            for slot in self.db.list() {
                let spec = slot.spec.lock().unwrap().clone();
                hub::include_saved(&mut rows, &spec);
            }
            self.inventory = Some((Instant::now(), rows));
        }
        let rows = self
            .inventory
            .as_ref()
            .unwrap()
            .1
            .iter()
            .filter(|r| {
                self.device
                    .matches(hub::Device::for_path(Path::new(&r.choice)))
            })
            .cloned()
            .collect::<Vec<_>>();
        let slots = self.db.list();
        let mut selected = None;
        panel(ui, |ui| {
            ui.horizontal(|ui| {
                title(ui, &format!("Downloaded models    {}", rows.len()));
                let size = rows.iter().map(|r| r.size).sum::<u64>();
                right(ui, |ui| {
                    label(ui, format!("{:.2} GB on disk", size as f64 / 1e9))
                });
            });
            if rows.is_empty() {
                label(ui, "Completed downloads will appear here.");
            }
            for r in rows {
                ui.separator();
                let profiles = slots
                    .iter()
                    .filter(|s| s.spec.lock().unwrap().path.starts_with(&r.folder))
                    .collect::<Vec<_>>();
                let saved = profiles.first().copied();
                ui.horizontal(|ui| {
                    brand::show(ui, Path::new(&r.choice), &r.repo);
                    if capabilities::visual_repo(&r.repo) || capabilities::visual_path(&r.folder) {
                        capabilities::eye(ui);
                    }
                    let width = (ui.available_width() - 225.).max(100.);
                    ui.allocate_ui_with_layout(
                        Vec2::new(width, 36.),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = 3.;
                            ui.add(
                                eg::Label::new(
                                    Text::new(display_name(&r.repo, &r.choice)).strong(),
                                )
                                .truncate(),
                            )
                            .on_hover_text(r.folder.display().to_string());
                            label(
                                ui,
                                format!(
                                    "{}   •   {:.2} GB",
                                    hub::variant(&r.choice),
                                    r.size as f64 / 1e9
                                ),
                            );
                        },
                    );
                    right(ui, |ui| {
                        if let Some(slot) = saved {
                            if ui
                                .small_button(format!("Profiles · {}", profiles.len()))
                                .clicked()
                            {
                                self.section = 2;
                            }
                            if profiles.iter().any(|s| s.ready()) {
                                label(ui, "Loaded");
                            } else if profiles.len() > 1 {
                                label(ui, "Choose profile");
                            } else if slot.status.lock().unwrap().phase == "Loading" {
                                ui.spinner();
                            } else if primary(ui, "Load") {
                                self.manage(slot.clone(), true);
                            }
                        } else if self.downloads.iter().any(|d| d.repo == r.repo) {
                            ui.spinner();
                        } else if primary(ui, "Configure") {
                            selected = Some((r.repo.clone(), r.choice.clone()));
                        }
                    });
                });
            }
        });
        if let Some((id, choice)) = selected {
            if let Ok(pkg) = hub::inspect(&id) {
                self.install_package(pkg, choice);
            }
        }
    }

    fn models(&mut self, ui: &mut Ui) {
        self.trial(ui);
        #[cfg(windows)]
        {
            use hub::Device;
            let previous = self.device;
            ui.columns(2, |columns| {
                for (col, (device, caption)) in columns.iter_mut().zip([
                    (Device::Gpu, "GPU   /   GGUF"),
                    (Device::Npu, "NPU   /   OpenVINO + ONNX"),
                ]) {
                    let active = self.device == device;
                    let mut text = Text::new(caption).size(16.).strong();
                    if active {
                        text = text.color(C::WHITE);
                    }
                    let mut button = Button::new(text).corner_radius(10);
                    if active {
                        button = button.fill(ACC);
                    }
                    if col
                        .add_sized([col.available_width(), 42.], button)
                        .clicked()
                    {
                        self.device = device;
                    }
                }
            });
            if previous != self.device {
                self.edit = None;
                self.installed = None;
                self.request += 1;
                self.searching = false;
                self.results = None;
                if self.section == 0 && !self.search.trim().is_empty() {
                    self.discover(self.search.trim().to_owned());
                }
                self.category = hub::Category::All;
                self.package = None;
            }
            label(ui, match self.device {
                Device::Gpu => "GGUF • 10 GB VRAM limit at 8K context • llama.cpp automatically configures CUDA.",
                Device::Npu => "OpenVINO and ONNX models • Auto uses Intel NPU when supported, otherwise CPU.",
            });
        }
        ui.horizontal_wrapped(|ui| {
            for (id, name) in ["Discover", "Downloaded", "Profiles"].iter().enumerate() {
                if ui.selectable_value(&mut self.section, id, *name).clicked() {
                    self.edit = None;
                    self.installed = None;
                }
            }
        });
        if self.section == 1 {
            self.downloaded_models(ui);
            return;
        }

        if let Some(mut spec) = self.edit.take() {
            let mut keep = true;
            panel(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    brand::show(ui, &spec.path, &spec.id);
                    if capabilities::vision(&spec) {
                        capabilities::eye(ui);
                    }
                    title(ui, &chat_header::title_for(&spec.id));
                });
                ui.collapsing("File location", |ui| {
                    let path = spec.path.display().to_string();
                    if ui.small_button("Copy path").clicked() {
                        ui.ctx().copy_text(path.clone());
                    }
                    ui.add(eg::Label::new(path).wrap().selectable(true));
                });
                #[cfg(windows)]
                let mut allowed = true;
                #[cfg(not(windows))]
                let allowed = true;
                ui.horizontal_wrapped(|ui| {
                    ui.label("Profile name");
                    ui.add(eg::TextEdit::singleline(&mut spec.id).desired_width(210.));
                    if !cfg!(windows) || !spec.gguf() {
                        eg::ComboBox::from_id_salt("task")
                            .selected_text(format!("{:?}", spec.task))
                            .show_ui(ui, |ui| {
                                for t in TASKS {
                                    ui.selectable_value(&mut spec.task, t, format!("{t:?}"));
                                }
                            });
                        eg::ComboBox::from_id_salt("backend")
                            .selected_text(&spec.backend)
                            .show_ui(ui, |ui| {
                                for b in MODES {
                                    ui.selectable_value(&mut spec.backend, b.into(), b);
                                }
                            });
                    }
                    ui.label("Unload after inactivity");
                    eg::ComboBox::from_id_salt("idle")
                        .selected_text(if spec.idle == 0 {
                            "Keep loaded".into()
                        } else {
                            format!("{} min", spec.idle)
                        })
                        .show_ui(ui, |ui| {
                            for n in [0, 5, 15, 30] {
                                ui.selectable_value(
                                    &mut spec.idle,
                                    n,
                                    if n == 0 {
                                        "Keep loaded".into()
                                    } else {
                                        format!("{n} min")
                                    },
                                );
                            }
                        });
                });
                #[cfg(windows)]
                if spec.gguf() {
                    spec.backend = "Auto".into();
                    spec.task = Task::Chat;
                    let limit = self.limits.get(&spec.path);
                    let choices = llama::lengths(limit.unwrap_or(0));
                    if let Some(max) = choices.last() {
                        if spec.window() > *max {
                            spec.context = Some(*max);
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        label(ui, "Conversation context");
                        let n = spec.window();
                        let fmt = |v: usize| {
                            if v == llama::LONG {
                                "1M · 1,048,576 tokens".to_owned()
                            } else {
                                format!("{v} tokens")
                            }
                        };
                        if choices.is_empty() {
                            label(ui, "Model context unavailable");
                            return;
                        }
                        eg::ComboBox::from_id_salt("gguf-context")
                            .selected_text(fmt(n))
                            .show_ui(ui, |ui| {
                                for v in choices {
                                    ui.selectable_value(&mut spec.context, Some(v), fmt(v));
                                }
                            });
                        label(
                            ui,
                            format!("Model limit {} tokens  •  Auto", limit.unwrap_or(0)),
                        );
                    });
                    let estimate = self.estimates.get(&spec);
                    allowed = limit.is_some() && estimate.starts_with("Estimated VRAM");
                    label(
                        ui,
                        if allowed {
                            "Within 10 GB VRAM budget"
                        } else if estimate.contains("exceeds") {
                            "Over 10 GB VRAM budget"
                        } else if estimate.starts_with("Estimating") {
                            "Checking 10 GB VRAM budget…"
                        } else {
                            "Unable to verify 10 GB VRAM budget"
                        },
                    );
                    label(ui, &estimate);
                    if estimate.contains("exceeds") {
                        if let Some(lower) = llama::lengths(limit.unwrap_or(0))
                            .into_iter()
                            .rev()
                            .find(|&v| v < spec.window() && v <= 8192)
                        {
                            if ui.button(format!("Try {lower} tokens")).clicked() {
                                spec.context = Some(lower);
                            }
                        }
                    }
                    label(ui,"File-backed weights use RAM as needed. Actual usage varies with the conversation.");
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled_ui(allowed, |ui| primary(ui, "Save model"))
                        .inner
                    {
                        match self.db.save(spec.clone(), self.installed.as_ref()) {
                            Ok(_) => {
                                self.device = hub::Device::for_path(&spec.path);
                                keep = false;
                                if matches!(spec.task, Task::Detect | Task::Image) {
                                    self.images.select(spec.task, spec.id.clone());
                                    self.tab = 5;
                                } else if matches!(spec.task, Task::Whisper | Task::Speech)
                                    && !self.audio.running
                                {
                                    self.audio.open_file(spec.id.clone());
                                    self.audio.output.clear();
                                    self.tab = 4;
                                }
                                self.section = 2;
                                self.error_popup.clear()
                            }
                            Err(e) => self.error_popup = e.to_string(),
                        }
                    }
                    if ui.button("Cancel").clicked() {
                        keep = false
                    }
                });
            });
            if keep {
                self.edit = Some(spec)
            } else {
                self.installed = None;
            }
        }
        if self.section == 2 {
            self.list(ui, true);
            return;
        }
        panel(ui, |ui| {
            title(ui, "Discover");
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(20.), eg::Sense::hover());
                let pen = Stroke::new(1.6_f32, ui.visuals().text_color());
                ui.painter()
                    .circle_stroke(rect.center() - eg::vec2(2., 2.), 6., pen);
                ui.painter()
                    .line_segment([rect.center() + eg::vec2(2., 2.), rect.right_bottom()], pen);
                let field = ui.add_sized(
                    [ui.available_width() - 150., 32.],
                    eg::TextEdit::singleline(&mut self.search)
                        .margin(6)
                        .hint_text("Search the Nexus catalog")
                        .desired_width(ui.available_width() - 185.),
                );
                ui.painter().rect_stroke(
                    field.rect,
                    5,
                    Stroke::new(
                        1_f32,
                        if field.has_focus() {
                            ACC
                        } else {
                            ui.visuals().widgets.noninteractive.bg_stroke.color
                        },
                    ),
                    eg::StrokeKind::Outside,
                );
                if ui.button("Search").clicked()
                    || (field.lost_focus() && ui.input(|i| i.key_pressed(eg::Key::Enter)))
                {
                    let q = self.search.trim().to_owned();
                    if q.is_empty() {
                        self.request += 1;
                        self.searching = false;
                        self.results = None;
                        self.package = None;
                        self.error_popup.clear();
                    } else {
                        self.discover(q);
                    }
                }
                if ui.button("Clear").clicked() {
                    self.request += 1;
                    self.searching = false;
                    self.package = None;
                    self.error_popup.clear();
                    self.results = None;
                    self.search.clear();
                }
            });
            if let Some(pkg) = self.package.take() {
                let mut keep = true;
                ui.separator();
                ui.horizontal(|ui| {
                    brand::show(ui, Path::new(""), &pkg.repo);
                    if capabilities::visual_repo(&pkg.repo) {
                        capabilities::eye(ui);
                    }
                    ui.strong(&pkg.repo);
                });
                label(
                    ui,
                    format!(
                        "Revision {}   ·   Download only trusted models. Check the license first.",
                        &pkg.rev[..10]
                    ),
                );
                ui.hyperlink_to(
                    "Model card and license",
                    format!("https://huggingface.co/{}", pkg.repo),
                );
                let options: Vec<_> = pkg
                    .options
                    .iter()
                    .filter(|f| self.device.matches(hub::Device::for_path(Path::new(f))))
                    .collect();
                if let Some(first) = options.first() {
                    if !options.contains(&&self.selected_file) {
                        self.selected_file = (*first).clone();
                    }
                    let option_title = |f: &str| {
                        let size = match pkg.size(f) {
                            Some(n) if n >= 1_000_000_000 => format!("{:.2} GB", n as f64 / 1e9),
                            Some(n) => format!("{:.1} MB", n as f64 / 1e6),
                            None => "Size unavailable".into(),
                        };
                        format!("{}    •    {}", hub::variant(f), size)
                    };
                    if options.len() > 1 {
                        label(ui, format!("Choose a file   /   {} options", options.len()));
                        eg::ComboBox::from_id_salt("model-variant")
                            .width(ui.available_width().min(440.))
                            .height(260.)
                            .selected_text(option_title(&self.selected_file))
                            .show_ui(ui, |ui| {
                                for f in options {
                                    ui.selectable_value(
                                        &mut self.selected_file,
                                        f.clone(),
                                        option_title(f),
                                    )
                                    .on_hover_text(f);
                                }
                            });
                    } else {
                        ui.strong(option_title(&self.selected_file));
                    }
                    let f = &self.selected_file;
                    ui.add(
                        eg::Label::new(Text::new(f).size(12.))
                            .wrap()
                            .selectable(true),
                    );
                    if f.ends_with(".gguf") {
                        label(ui,"Only the verified variant is available. Longer contexts use more VRAM.");
                    }
                    if self.downloads.iter().any(|d| d.repo == pkg.repo) {
                        label(ui, "Download in progress");
                    } else if primary(
                        ui,
                        &pkg.size(f)
                            .map(|n| format!("Download · {:.2} GB", n as f64 / 1e9))
                            .unwrap_or_else(|| "Download".into()),
                    ) {
                        self.install_package(pkg.clone(), f.clone());
                        keep = false
                    }
                } else {
                    label(ui, "No files for this device. Try the other tab.");
                }
                if ui.button("Close").clicked() {
                    keep = false
                }
                if keep {
                    self.package = Some(pkg)
                }
            }
            let catalog;
            let entries = match &self.results {
                Some(results) => results,
                None => {
                    catalog = hub::catalog();
                    &catalog
                }
            };
            let entries: Vec<_> = entries
                .iter()
                .filter(|e| self.device.matches(e.device))
                .collect();
            ui.horizontal_wrapped(|ui| {
                if self.category == hub::Category::All
                    && entries
                        .first()
                        .is_some_and(|first| entries.iter().all(|e| e.category == first.category))
                {
                    return;
                }
                for category in hub::FILTERS {
                    let count = entries
                        .iter()
                        .filter(|e| category == hub::Category::All || e.category == category)
                        .count();
                    if category == hub::Category::All || count > 0 || self.category == category {
                        ui.selectable_value(
                            &mut self.category,
                            category,
                            format!("{category:?}  {count}"),
                        );
                    }
                }
            });
            let category = self.category;
            let mut visible = entries
                .iter()
                .filter(|e| category == hub::Category::All || e.category == category)
                .peekable();
            if self.searching {
                ui.spinner();
            } else if visible.peek().is_none() {
                label(ui, "No matching models. Select All or try another search.");
            }
            let mut inspect = None;
            let mut playground = None;
            for entry in visible {
                let id = &entry.id;
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    brand::show(ui, Path::new(""), id);
                    if capabilities::visual_repo(id) {
                        capabilities::eye(ui);
                    }
                    ui.vertical(|ui| {
                        ui.set_max_width((ui.available_width() - 130.).max(200.));
                        ui.strong(display_name(id, &entry.choice)).on_hover_text(id);
                        let size = entry.size;
                        if entry.vram_mib > 0 {
                            let memory = format!("{:.2} GiB at 8K", entry.vram_mib as f64 / 1024.);
                            let file = size
                                .map(|n| format!("Download {:.2} GB", n as f64 / 1e9))
                                .unwrap_or_else(|| "Download size unknown".into());
                            label(ui, format!("{file}   ·   VRAM ≈{memory}"));
                        } else {
                            if let Some(n) = size {
                                label(
                                    ui,
                                    if n < 1_000_000_000 {
                                        format!("Download {:.1} MB", n as f64 / 1e6)
                                    } else {
                                        format!("Download {:.2} GB", n as f64 / 1e9)
                                    },
                                );
                            }
                            if entry.category == hub::Category::Video {
                                label(
                                    ui,
                                    format!(
                                        "Video  /  {}  /  Hugging Face only • No local inference",
                                        entry.description
                                    ),
                                );
                            } else if entry
                                .description
                                .starts_with(&format!("{:?}", entry.category))
                            {
                                label(ui, &entry.description);
                            } else {
                                label(
                                    ui,
                                    format!("{:?}  /  {}", entry.category, entry.description),
                                );
                            }
                        }
                    });
                    right(ui, |ui| {
                        if ui.button("View files").clicked() {
                            inspect = Some(id.clone());
                        }
                        if matches!(
                            id.as_str(),
                            "webml/yolov8n" | "OpenVINO/stable-diffusion-v1-5-int8-ov"
                        ) && ui.button("Try").clicked()
                        {
                            playground = Some(if id.contains("yolo") {
                                Task::Detect
                            } else {
                                Task::Image
                            });
                        }
                    });
                });
            }
            if let Some(task) = playground {
                self.images.select(task, String::new());
                self.tab = 5;
            }
            if let Some(id) = inspect {
                self.discover(id);
            }
        });
    }
    fn chat_model(&mut self, slot: Arc<Slot>, load: bool) {
        self.chat_transition = true;
        self.picking_chat = true;
        self.job(move |db| {
            let result = if load {
                db.load(&slot)
                    .map(|_| Some(slot.spec.lock().unwrap().id.clone()))
                    .map_err(|e| clean(&format!("{e:#}")))
            } else {
                slot.unload(true);
                Ok(None)
            };
            Ok(Event::ChatModel(result))
        });
    }
    fn chat(&mut self, ui: &mut Ui) {
        let mut options: Vec<_> = self
            .db
            .list()
            .into_iter()
            .filter_map(|slot| {
                if !slot.ready() {
                    return None;
                }
                let spec = slot.spec.lock().unwrap().clone();
                if !matches!(spec.task, Task::Chat | Task::Vlm) {
                    return None;
                }
                let state = slot.status.lock().unwrap();
                Some(chat_header::Model {
                    spec,
                    phase: state.phase,
                    device: state.actual.clone(),
                })
            })
            .collect();
        let ready = options.iter().any(|m| m.spec.id == self.selection);
        if !ready && !self.conversation.messages.is_empty() {
            let slot = self
                .db
                .get(&self.selection)
                .ok()
                .filter(|s| matches!(s.spec.lock().unwrap().task, Task::Chat | Task::Vlm));
            let mut spec = slot
                .as_ref()
                .map(|s| s.spec.lock().unwrap().clone())
                .unwrap_or_else(|| Spec::from_path(PathBuf::new()));
            spec.id = self.selection.clone();
            let phase = if let Some(s) = &slot {
                s.status.lock().unwrap().phase
            } else {
                "Model unavailable"
            };
            options.push(chat_header::Model {
                spec,
                phase,
                device: String::new(),
            });
        }
        let Some(first) = options.first().filter(|_| !self.picking_chat) else {
            let profiles: Vec<_> = self
                .db
                .list()
                .into_iter()
                .filter_map(|slot| {
                    let spec = slot.spec.lock().unwrap().clone();
                    if !matches!(spec.task, Task::Chat | Task::Vlm) {
                        return None;
                    }
                    let loading = slot.status.lock().unwrap().phase == "Loading";
                    Some((slot, spec, loading))
                })
                .collect();
            let loading = profiles.iter().any(|(_, _, loading)| *loading);
            panel(ui, |u| {
                let browse = chat_view::heading(u, profiles.len());
                for (slot, spec, pending) in profiles {
                    let loaded = slot.ready();
                    if chat_view::profile(
                        u,
                        &spec,
                        pending,
                        loaded,
                        !loading && !self.busy && !self.chat_transition,
                    ) {
                        if loaded {
                            self.history
                                .switch(&mut self.conversation, &self.selection, &spec.id);
                            self.selection = spec.id;
                            self.picking_chat = false;
                        } else {
                            self.chat_model(slot, true);
                        }
                    }
                }
                if browse {
                    self.section = 0;
                    self.category = hub::Category::Chat;
                    self.search.clear();
                    self.results = None;
                    self.package = None;
                    self.edit = None;
                    self.request += 1;
                    self.searching = false;
                    self.tab = 2
                }
            });
            return;
        };
        let old = self.selection.clone();
        if !options.iter().any(|m| m.spec.id == old) && !self.busy {
            self.selection = first.spec.id.clone();
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.busy, chat_view::back_button).clicked() {
                self.picking_chat = true;
            }
            right(ui, |ui| {
                if let Ok(slot) = self.db.get(&self.selection) {
                    if slot.ready()
                        && ui
                            .add_enabled(!self.busy, chat_view::unload_button)
                            .clicked()
                    {
                        self.chat_model(slot, false);
                    }
                }
            });
        });
        if self.picking_chat {
            return;
        }
        let reset = chat_header::show(ui, &options, &mut self.selection, self.busy);
        self.history
            .switch(&mut self.conversation, &old, &self.selection);
        if reset {
            self.history
                .archive(&mut self.conversation, &self.selection);
            return;
        }
        let can_send = self.db.get(&self.selection).is_ok_and(|s| {
            s.ready() && matches!(s.spec.lock().unwrap().task, Task::Chat | Task::Vlm)
        });
        let active = options
            .iter()
            .find(|m| m.spec.id == self.selection)
            .unwrap_or(first);
        let vision = active.vision();
        let thinking = active.thinking();
        if active.direct_text_only() {
            label(ui, "Text only  ·  NPU projections and CPU attention  ·  1,024 tokens  ·  Replies may take several minutes");
        }
        let mut resume = false;
        panel(ui, |ui| {
            let preview_height = if vision && self.conversation.attachment.is_some() {
                62.
            } else {
                0.
            };
            let height = (ui.ctx().screen_rect().height() - 443. - preview_height).max(100.);
            eg::ScrollArea::vertical()
                .id_salt(("chat history", &self.conversation.id))
                .stick_to_bottom(true)
                .animated(false)
                .max_height(height)
                .show(ui, |ui| {
                    ui.set_min_height(height);
                    if self.conversation.messages.is_empty() {
                        ui.add_space(height * 0.28);
                        ui.vertical_centered(|ui| {
                            title(ui, "Start a conversation");
                            {
                                label(ui, "This conversation stays on your computer.");
                            }
                        });
                    }
                    for (i, (role, text, rate)) in self.conversation.messages.iter().enumerate() {
                        ui.push_id(i, |ui| {
                            if role == "user" {
                                if let Some(image) = self.conversation.thumbnails.get(&i) {
                                    ui.horizontal(|ui| {
                                        right(ui, |ui| image.show(ui, eg::vec2(112., 84.)))
                                    });
                                    ui.add_space(2.);
                                }
                                chat_view::question(ui, text);
                            } else {
                                chat_view::reply(ui, &active.spec, text);
                                if self.busy
                                    && text.is_empty()
                                    && i + 1 == self.conversation.messages.len()
                                {
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        label(
                                            ui,
                                            if self.conversation.thinking > 0 {
                                                "Thinking…"
                                            } else {
                                                "Generating…"
                                            },
                                        );
                                    });
                                }
                                ui.horizontal_wrapped(|ui| {
                                    chat_view::actions(ui, *rate, text);
                                    if self.retried.as_ref().is_some_and(|(id, index)| {
                                        id == &self.conversation.id && *index == i
                                    }) {
                                        label(
                                            ui,
                                            "Thinking budget reached · Retried with Thinking off",
                                        );
                                    }
                                    match self.conversation.endings.get(i / 2) {
                                        Some(Finish::Stopped) => label(ui, "Stopped"),
                                        Some(Finish::Failed) => label(ui, "Request failed"),
                                        Some(Finish::Limit) => {
                                            label(ui, "Response limit reached");
                                            if can_send
                                                && !self.busy
                                                && i + 1 == self.conversation.messages.len()
                                                && ui.button("Continue").clicked()
                                            {
                                                resume = true;
                                            }
                                        }
                                        _ => (),
                                    }
                                });
                            }
                            ui.add_space(10.);
                        });
                    }
                    chat_view::follow_sent_message(ui, &mut self.conversation.scroll_to_latest);
                });
        });
        let id = ui.make_persistent_id(("composer", &self.conversation.id));
        let focused = ui.memory(|m| m.has_focus(id));
        let dark = ui.visuals().dark_mode;
        let edge = if focused {
            ACC
        } else if dark {
            C::from_rgb(61, 66, 90)
        } else {
            C::from_rgb(208, 213, 232)
        };
        Frame::new()
            .fill(if dark {
                C::from_rgb(29, 33, 47)
            } else {
                C::WHITE
            })
            .corner_radius(17)
            .inner_margin(eg::Margin::symmetric(13, 11))
            .stroke(Stroke::new(1.2_f32, edge))
            .show(ui, |ui| {
                self.composer(ui, id, can_send, vision, thinking, resume);
            });
    }
    fn composer(
        &mut self,
        ui: &mut Ui,
        id: eg::Id,
        can_send: bool,
        vision: bool,
        thinking: bool,
        resume: bool,
    ) {
        ui.set_min_width(ui.available_width());
        if !can_send && !self.busy {
            if let Some(slot) = self
                .db
                .get(&self.selection)
                .ok()
                .filter(|s| matches!(s.spec.lock().unwrap().task, Task::Chat | Task::Vlm))
            {
                let status = slot.status.lock().unwrap().clone();
                if status.phase == "Loading" {
                    ui.spinner();
                    label(ui, phase_label(&status));
                } else if primary(ui, "Load model to continue") {
                    self.manage(slot, true);
                }
            } else {
                label(ui, "Read only · This model is no longer in your library.");
            }
            return;
        }

        let enter = !self.busy
            && ui.memory(|m| m.has_focus(id))
            && ui.input_mut(|i| take_submit(&mut i.events));
        let width = ui.available_width();
        let input = eg::ScrollArea::vertical()
            .id_salt(id.with("scroll"))
            .max_height(136.)
            .max_width(width)
            .show(ui, |ui| {
                ui.add_enabled(
                    !self.busy,
                    eg::TextEdit::multiline(&mut self.conversation.input)
                        .id(id)
                        .desired_rows(1)
                        .return_key(eg::KeyboardShortcut::new(
                            eg::Modifiers::SHIFT,
                            eg::Key::Enter,
                        ))
                        .frame(false)
                        .font(eg::FontId::proportional(15.))
                        .desired_width(width - 14.)
                        .hint_text("Message this model…")
                        .margin(6),
                )
            })
            .inner;
        let valid = !self.conversation.input.trim().is_empty();
        let send = capabilities::toolbar(
            ui,
            &mut self.conversation,
            vision,
            thinking,
            self.busy,
            valid,
            &mut self.error_popup,
        );
        if self.busy {
            if send {
                self.cancel.store(true, Ordering::SeqCst);
            }
        } else {
            if !resume && !(valid && (send || enter)) {
                return;
            }
            let Ok(slot) = self.db.get(&self.selection) else {
                return;
            };
            let image = if vision && !resume {
                self.conversation.attachment.take().map(|attachment| {
                    self.conversation
                        .thumbnails
                        .insert(self.conversation.messages.len(), attachment.thumbnail);
                    STANDARD.encode(attachment.data)
                })
            } else {
                None
            };
            let budget = if thinking {
                self.conversation.thinking.min(1024)
            } else {
                0
            };
            self.conversation.messages.push((
                "user".into(),
                if resume {
                    "Continue the previous response from where it ended, without repeating it."
                        .into()
                } else {
                    std::mem::take(&mut self.conversation.input)
                },
                None,
            ));
            let history = self.conversation.prompt_messages();
            self.conversation
                .messages
                .push(("assistant".into(), String::new(), None));
            let mut request = json!({"messages":history,"fit_history":true,"max_tokens":512+budget,"thinking_budget":budget});
            if let Some(image) = image {
                request["image"] = json!(image);
            }
            self.conversation.scroll_to_latest = true;
            ui.ctx().request_repaint();
            self.conversation.updated = chrono::Utc::now().timestamp_micros();
            self.save_chat();
            self.busy = true;
            self.cancel.store(false, Ordering::SeqCst);
            let db = self.db.clone();
            let tx = self.tx.clone();
            let stop = self.cancel.clone();
            std::thread::spawn(move || {
                let started = Instant::now();
                let emit = |s: &str| {
                    !stop.load(Ordering::SeqCst)
                        && (s.is_empty() || tx.send(Event::Token(s.into())).is_ok())
                };
                let out = db.infer(&slot, request, emit);
                if out.as_ref().is_ok_and(|v| v["direct_retry"] == true) {
                    let _ = tx.send(Event::Retried);
                }
                let rate = out
                    .as_ref()
                    .ok()
                    .and_then(|v| {
                        v["decode_tok_s"].as_f64().filter(|n| *n > 0.).or_else(|| {
                            v["tokens"]
                                .as_f64()
                                .map(|n| n / started.elapsed().as_secs_f64().max(0.000001))
                        })
                    })
                    .filter(|n| n.is_finite() && *n > 0.);
                let end = if stop.load(Ordering::SeqCst) {
                    Finish::Stopped
                } else {
                    out.as_ref()
                        .map(|v| finish(v, false))
                        .unwrap_or(Finish::Failed)
                };
                let answer = match out {
                    Ok(v) => v["text"].as_str().unwrap_or_default().into(),
                    Err(_) if end == Finish::Stopped => String::new(),
                    Err(e) => clean(&e.to_string()),
                };
                let _ = tx.send(Event::Answer(answer, rate, end));
            });
            input.request_focus();
        }
    }
    fn server(&mut self, ui: &mut Ui) {
        panel(ui, |ui| {
            ui.horizontal(|ui| {
                title(ui, "Local API");
                right(ui, |ui| {
                    if self.stop.is_some() {
                        if ui.button("Stop server").clicked() {
                            if let Some(stop) = self.stop.take() {
                                let _ = stop.send(());
                            }
                            self.online = false;
                        }
                    } else if primary(ui, "Start server") {
                        self.config.lan = if self.lan {
                            match self.addr.parse() {
                                Ok(a) => Some(a),
                                Err(_) => {
                                    self.error_popup = "Enter an IPv4 address and port".into();
                                    return;
                                }
                            }
                        } else {
                            None
                        };
                        if !self.custom {
                            self.config.cert = None;
                            self.config.key = None;
                        }
                        if self.custom
                            && self.lan
                            && (self.config.cert.is_none() || self.config.key.is_none())
                        {
                            self.error_popup = "Choose the certificate and key files".into();
                            return;
                        }
                        let (tx, rx) = tokio::sync::oneshot::channel();
                        self.stop = Some(tx);
                        let cfg = self.config.clone();
                        let db = self.db.clone();
                        let events = self.tx.clone();
                        self.thread.spawn(async move {
                            let res = api::serve(db, cfg, rx, || {
                                let _ = events.send(Event::Started);
                            })
                            .await;
                            let _ = events.send(Event::Stopped(res.err().map(|e| e.to_string())));
                        });
                        self.error_popup.clear();
                    }
                });
            });
            let auth = if !self.config.keys.user.is_empty() {
                "Key required"
            } else {
                match access::List::read(&self.db.home) {
                    Ok(l) if !l.protected => "No key",
                    Ok(_) => "Key required",
                    Err(_) => "Key status unavailable",
                }
            };
            label(
                ui,
                format!(
                    "{} · Local · Port {} · {auth}",
                    if self.online {
                        "Online"
                    } else if self.stop.is_some() {
                        "Starting"
                    } else {
                        "Offline"
                    },
                    self.config.port
                ),
            );
            if self.lan {
                label(ui, format!("LAN · https://{} · Key required", self.addr));
            }
            ui.add_enabled_ui(self.stop.is_none(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("Port");
                    ui.add(eg::DragValue::new(&mut self.config.port).range(1024..=65535));
                });
            });
            ui.separator();
            for (label_text, url) in [
                (
                    "OpenAI",
                    format!("http://127.0.0.1:{}/v1", self.config.port),
                ),
                ("Ollama", format!("http://127.0.0.1:{}", self.config.port)),
                (
                    "Docker",
                    format!("http://host.docker.internal:{}/v1", self.config.port),
                ),
            ] {
                ui.horizontal_wrapped(|ui| {
                    ui.add_sized([80., 24.], eg::Label::new(Text::new(label_text).strong()));
                    ui.monospace(&url);
                    right(ui, |ui| {
                        let copied = self.copied.is_some_and(|(id, t)| {
                            id == label_text && t.elapsed() < Duration::from_secs(2)
                        });
                        if ui
                            .small_button(if copied { "Copied" } else { "Copy" })
                            .clicked()
                        {
                            self.copied = Some((label_text, Instant::now()));
                            ui.ctx().copy_text(url)
                        }
                    });
                });
            }
        });
        panel(ui, |ui| {
            title(ui, "Local MCP server");
            label(ui, "Connect a trusted MCP client over stdio. The client starts a separate Nexus process and loads models on demand.");
            ui.horizontal_wrapped(|ui| {
                ui.monospace("nexus mcp");
                if ui
                    .button(
                        if self.copied.is_some_and(|(id, t)| {
                            id == "MCP" && t.elapsed() < Duration::from_secs(2)
                        }) {
                            "Copied"
                        } else {
                            "Copy MCP config"
                        },
                    )
                    .clicked()
                {
                    match mcp::config() {
                        Ok(config) => {
                            ui.ctx().copy_text(config);
                            self.copied = Some(("MCP", Instant::now()));
                        }
                        Err(err) => self.error_popup = err.to_string(),
                    }
                }
            });
            ui.collapsing("9 tools", |ui| {
                for row in [
                    "Models   ·   list_models",
                    "Text   ·   chat, embed",
                    "Audio   ·   transcribe, speech",
                    "Images   ·   detect, generate_image, visual_chat",
                    "Tensors   ·   infer",
                ] {
                    ui.monospace(row);
                }
            });
        });
        panel(ui, |ui| {
            self.access.show(ui, &self.db.home, &self.config.keys);
        });
        panel(ui, |ui| {
            title(ui, "Network access");
            ui.add_enabled_ui(self.stop.is_none(),|ui|{
 ui.checkbox(&mut self.lan,"Allow LAN clients over HTTPS");
 if self.lan{
 ui.horizontal(|ui|{ui.label("Local address");ui.text_edit_singleline(&mut self.addr);});
 ui.checkbox(&mut self.custom,"Use a custom certificate");
 if self.custom{
 for (name,key) in [("Certificate PEM",&mut self.config.cert),("Private key PEM",&mut self.config.key)]{ui.horizontal_wrapped(|ui|{if ui.button(name).clicked(){*key=rfd::FileDialog::new().pick_file()}if let Some(p)=key{label(ui,p.display().to_string())}});}
 }else{label(ui,"An automatic certificate will be created for this address. Share only certificate.pem.");
 if ui.button("Open certificate directory").clicked(){let _=std::process::Command::new(if cfg!(target_os="macos"){"/usr/bin/open"}else{"explorer.exe"}).arg(self.db.home.join("tls")).spawn();}}
 }
 });
            if self.lan {
                ui.monospace(format!("https://{}", self.addr));
            }
        });
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &eg::Context, _: &mut eframe::Frame) {
        self.updates.tick();
        #[cfg(windows)]
        if self.updates.progress_page(ctx, self.logo.id()) {
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(if self.busy { 40 } else { 500 }));
        while let Ok(event) = self.rx.try_recv() {
            match event {
                Event::ChatModel(result) => {
                    self.chat_transition = false;
                    match result {
                        Ok(Some(id)) => {
                            self.history
                                .switch(&mut self.conversation, &self.selection, &id);
                            self.selection = id;
                            self.picking_chat = false;
                            self.error_popup.clear();
                        }
                        Ok(None) => {}
                        Err(e) => self.error_popup = e,
                    }
                }
                Event::Started => {
                    self.online = true;
                }
                Event::Error(s) => self.error_popup = s,
                Event::Managed => {}
                Event::Trial(model, output) => self.trial_result = Some((model, output)),
                Event::Retried => {
                    self.retried = Some((
                        self.conversation.id.clone(),
                        self.conversation.messages.len().saturating_sub(1),
                    ))
                }
                Event::Audio(result) => {
                    self.audio.running = false;
                    self.error_popup.clear();
                    self.audio.output = result.unwrap_or_else(|err| format!("Audio error • {err}"));
                }
                Event::Discovery(id, result) => {
                    if id != self.request {
                        continue;
                    }
                    self.searching = false;
                    match result {
                        Ok(Discovery::Results(v)) => {
                            self.results = Some(v);
                            self.package = None;
                        }
                        Ok(Discovery::Files(pkg)) => {
                            self.error_popup.clear();
                            if !pkg
                                .options
                                .iter()
                                .any(|f| self.device.matches(hub::Device::for_path(Path::new(f))))
                            {
                                self.device = hub::Device::for_path(Path::new(&pkg.options[0]));
                                self.results = None;
                            }
                            self.selected_file.clear();
                            self.package = Some(pkg);
                        }
                        Err(err) => self.error_popup = err,
                    }
                }
                Event::Progress(repo, file, done, cached, now) => {
                    if let Some(d) = self.downloads.iter_mut().find(|d| d.repo == repo) {
                        d.update(file, done, cached, now);
                    }
                }
                Event::Imported(repo, result) => {
                    self.inventory = None;
                    #[cfg(windows)]
                    {
                        self.limits = Default::default();
                    }
                    self.downloads.retain(|d| d.repo != repo);
                    let s = match result {
                        Ok(s) => s,
                        Err(e) => {
                            self.error_popup = format!("{repo} • {e}");
                            continue;
                        }
                    };

                    self.device = hub::Device::for_path(&s.spec().path);
                    self.section = 2;
                    self.edit = Some(s.spec().clone());
                    self.installed = Some(s);
                }
                Event::Token(chunk) => {
                    if let Some((_, s, _)) = self.conversation.messages.last_mut() {
                        s.push_str(&chunk)
                    }
                }
                Event::Answer(text, rate, end) => {
                    self.conversation.endings.push(end);
                    if let Some((_, s, value)) = self.conversation.messages.last_mut() {
                        *value = rate;
                        if s.is_empty() {
                            *s = text
                        }
                    }
                    self.busy = false;
                    self.save_chat();
                }
                Event::Stopped(s) => {
                    self.stop = None;
                    self.online = false;
                    if let Some(error) = s {
                        self.error_popup = error;
                    }
                }
            }
        }
        self.leave_audio();
        self.access.confirm(ctx);
        let bg = if self.dark {
            C::from_rgb(17, 20, 29)
        } else {
            C::from_rgb(245, 246, 251)
        };
        eg::SidePanel::left("workspace")
            .exact_width(190.)
            .resizable(false)
            .frame(Frame::new().fill(NAV).inner_margin(16))
            .show(ctx, |ui| {
                ui.add_space(9.);
                ui.horizontal(|ui| {
                    ui.image((self.logo.id(), Vec2::splat(40.)));
                    ui.label(Text::new("Nexus").size(23.).strong().color(C::WHITE));
                });
                let compact =
                    ui.available_height() < 570. || (self.tab == 1 && ui.available_height() < 810.);
                ui.add_space(if compact { 6. } else { 29. });
                ui.label(Text::new("WORKSPACE").size(11.).color(SOFT));
                ui.add_space(6.);
                for i in [0, 1, 4, 5, 2, 3, 6] {
                    let t = &TABS[i];
                    let (rect, click) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), if compact { 30. } else { 43. }),
                        eg::Sense::click(),
                    );
                    let active = self.tab == i;
                    if active || click.hovered() {
                        ui.painter().rect_filled(rect, 8, C::from_rgb(43, 49, 86));
                    }
                    let ink = if active { C::WHITE } else { SOFT };
                    let a = rect.left_center() + Vec2::new(20., 0.);
                    let pen = ui.painter();
                    let stroke = Stroke::new(1.6_f32, ink);
                    match i {
                        0 => {
                            for x in [-4.5, 4.5] {
                                for y in [-4.5, 4.5] {
                                    pen.rect_filled(
                                        eg::Rect::from_center_size(
                                            a + eg::vec2(x, y),
                                            Vec2::splat(6.5),
                                        ),
                                        2,
                                        ink,
                                    );
                                }
                            }
                        }
                        1 => {
                            pen.rect_stroke(
                                eg::Rect::from_center_size(a, Vec2::new(16., 13.)),
                                4,
                                stroke,
                                eg::StrokeKind::Middle,
                            );
                            pen.line_segment(
                                [a + eg::vec2(-4., 6.), a + eg::vec2(-6., 10.)],
                                stroke,
                            );
                        }
                        2 => {
                            for y in [-4., 0., 4.] {
                                pen.add(eg::Shape::line(
                                    vec![
                                        a + eg::vec2(-8., y - 2.),
                                        a + eg::vec2(0., y + 2.),
                                        a + eg::vec2(8., y - 2.),
                                    ],
                                    stroke,
                                ));
                            }
                        }
                        6 => {
                            let at = |x, y| a + eg::vec2(x, y);
                            pen.line_segment([at(0., -8.), at(0., 3.)], stroke);
                            pen.add(eg::Shape::line(
                                vec![at(-5., -2.), at(0., 3.), at(5., -2.)],
                                stroke,
                            ));
                            pen.line_segment([at(-7., 7.), at(7., 7.)], stroke);
                            if self.updates.badge() {
                                pen.circle_filled(
                                    rect.right_center() - eg::vec2(12., 0.),
                                    4.,
                                    MINT,
                                );
                            }
                        }
                        5 => {
                            pen.rect_stroke(
                                eg::Rect::from_center_size(a, Vec2::new(17., 15.)),
                                3,
                                stroke,
                                eg::StrokeKind::Middle,
                            );
                            pen.circle_filled(a + eg::vec2(4., -3.), 1.6, ink);
                            pen.add(eg::Shape::line(
                                vec![
                                    a + eg::vec2(-8., 4.),
                                    a + eg::vec2(-2., -2.),
                                    a + eg::vec2(6., 6.),
                                ],
                                stroke,
                            ));
                        }
                        4 => {
                            for (x, h) in [(-8., 3.), (-4., 6.), (0., 9.), (4., 5.), (8., 2.)] {
                                pen.line_segment([a + eg::vec2(x, -h), a + eg::vec2(x, h)], stroke);
                            }
                        }
                        _ => {
                            for y in [-4.5, 4.5] {
                                pen.rect_stroke(
                                    eg::Rect::from_center_size(
                                        a + eg::vec2(0., y),
                                        Vec2::new(16., 6.),
                                    ),
                                    2,
                                    stroke,
                                    eg::StrokeKind::Middle,
                                );
                            }
                        }
                    }
                    ui.painter().text(
                        rect.left_center() + eg::vec2(40., 0.),
                        eg::Align2::LEFT_CENTER,
                        *t,
                        eg::FontId::proportional(15.),
                        ink,
                    );
                    if i == 3 {
                        pen.text(
                            rect.right_center() - eg::vec2(6., 0.),
                            eg::Align2::RIGHT_CENTER,
                            if self.online {
                                "Online"
                            } else if self.stop.is_some() {
                                "Starting"
                            } else {
                                "Offline"
                            },
                            eg::FontId::proportional(12.),
                            if self.online { MINT } else { SOFT },
                        );
                    }
                    if click
                        .on_hover_cursor(eg::CursorIcon::PointingHand)
                        .clicked()
                    {
                        self.tab = i
                    }
                }
                if self.tab == 1 {
                    self.chat_sidebar(ui);
                }
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    ui.label(
                        Text::new(format!(
                            "v{}  /  {}",
                            env!("CARGO_PKG_VERSION"),
                            std::env::consts::ARCH
                        ))
                        .size(11.)
                        .color(SOFT),
                    );
                    if theme_button(ui, self.dark) {
                        self.dark = !self.dark;
                        ctx.set_visuals(if self.dark {
                            eg::Visuals::dark()
                        } else {
                            eg::Visuals::light()
                        });
                    }
                });
            });
        eg::CentralPanel::default()
            .frame(Frame::new().fill(bg).inner_margin(25))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        label(ui, "LOCAL WORKSPACE");
                        ui.label(Text::new(TABS[self.tab]).strong().size(28.));
                    });
                });
                ui.add_space(12.);
                if !self.downloads.is_empty() {
                    ctx.request_repaint_after(Duration::from_millis(125));
                    eg::ScrollArea::vertical()
                        .id_salt("model downloads")
                        .max_height(160.)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for d in &self.downloads {
                                d.show(ui);
                            }
                        });
                }
                if !self.error_popup.is_empty() {
                    let note = clean(&self.error_popup);
                    eg::Area::new("notification".into())
                        .order(eg::Order::Foreground)
                        .anchor(eg::Align2::RIGHT_TOP, [-18., 12.])
                        .show(ctx, |ui| {
                            Frame::popup(ui.style()).show(ui, |ui| {
                                ui.set_width(345.);
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [256., 24.],
                                        eg::Label::new(note.lines().next().unwrap_or("Notice"))
                                            .truncate(),
                                    )
                                    .on_hover_text(short(&note));
                                    if ui.small_button("Dismiss").clicked() {
                                        self.error_popup.clear();
                                    }
                                });
                                ui.collapsing("Details", |ui| {
                                    if ui.small_button("Copy details").clicked() {
                                        ui.ctx().copy_text(note.clone());
                                    }
                                    eg::ScrollArea::vertical().max_height(210.).show(ui, |ui| {
                                        ui.add(eg::Label::new(&note).selectable(true).wrap());
                                    });
                                });
                            });
                        });
                }
                eg::ScrollArea::vertical()
                    .id_salt(self.tab)
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.tab {
                        0 => {
                            self.hardware(ui);
                            self.list(ui, false)
                        }
                        1 => self.chat(ui),
                        2 => self.models(ui),
                        4 => self.audio_page(ui),
                        5 => self.image_page(ui),
                        6 => self.updates.show(
                            ui,
                            self.busy
                                || !self.conversation.input.trim().is_empty()
                                || self.conversation.attachment.is_some()
                                || self.audio.running
                                || self.images.running()
                                || self.chat_transition
                                || !self.downloads.is_empty()
                                || self.stop.is_some(),
                        ),
                        _ => self.server(ui),
                    });
            });
        if self.tab == 1 {
            if let Err(e) =
                self.history
                    .remember(&self.db.home, &self.selection, &self.conversation)
            {
                self.error_popup = format!("Could not remember the selected conversation · {e}");
            }
        }
        #[cfg(windows)]
        if self.error_popup.is_empty() && self.updates.driver_notice(ctx, self.tab == 6) {
            self.tab = 6;
        }
        if self.busy && ctx.input(|input| input.viewport().close_requested()) {
            self.save_chat();
        }
    }
}
pub fn open(db: Arc<Manager>, cfg: api::Server) -> Result<()> {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/window.png"))?;
    let mark = eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/sidebar.png"))?;
    let image = eg::ColorImage::from_rgba_unmultiplied(
        [mark.width as usize, mark.height as usize],
        &mark.rgba,
    );
    let options = eframe::NativeOptions {
        viewport: eg::ViewportBuilder::default()
            .with_icon(icon)
            .with_inner_size([1110., 780.])
            .with_min_inner_size([865., 600.]),
        ..Default::default()
    };
    eframe::run_native(
        "Nexus",
        options,
        Box::new(move |cc| {
            markdown::install_fonts(&cc.egui_ctx);
            cc.egui_ctx.set_visuals(eg::Visuals::light());
            cc.egui_ctx.style_mut(|s| {
                s.spacing.item_spacing = Vec2::new(10., 8.);
                s.spacing.button_padding = Vec2::new(13., 8.);
                s.spacing.interact_size.y = 30.;
                s.text_styles
                    .insert(eg::TextStyle::Body, eg::FontId::proportional(14.));
            });
            let logo = cc
                .egui_ctx
                .load_texture("Nexus mark", image, eg::TextureOptions::LINEAR);
            Ok(Box::new(App::new(db, cfg, logo)))
        }),
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))
}
