use eframe::egui::{self as eg, pos2, vec2, Align2, Color32 as C, FontId, Rect, Stroke, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Phase {
    #[default]
    Check,
    Download(u64, u64),
    Verified,
    Prepare,
    Verify(u8),
    Component(u8),
    Install(u8),
    Restart,
}

impl Phase {
    fn details(self) -> (usize, &'static str, Option<u8>, String) {
        match self {
            Self::Check => (0, "Checking release", None, "Connecting to GitHub".into()),
            Self::Download(n, total) => (
                0,
                "Downloading update",
                Some((n.min(total) * 100 / total.max(1)) as u8),
                format!("{:.1} of {:.1} MB", n as f64 / 1e6, total as f64 / 1e6),
            ),
            Self::Verified => (0, "Download complete", Some(100), "SHA-256 verified".into()),
            Self::Prepare => (
                1,
                "Preparing update",
                None,
                "Opening verified package".into(),
            ),
            Self::Verify(pct) => (
                1,
                "Checking components",
                Some(pct),
                "Reusing installed files where possible".into(),
            ),
            Self::Component(pct) => (
                1,
                "Downloading component",
                Some(pct),
                "Required runtime files".into(),
            ),
            Self::Install(pct) => (
                2,
                "Installing update",
                Some(pct),
                "Applying changes to Nexus".into(),
            ),
            Self::Restart => (3, "Restarting Nexus", Some(100), "Update installed".into()),
        }
    }
}

pub(super) fn draw(
    ctx: &eg::Context,
    logo: eg::TextureId,
    current: &str,
    target: Option<&str>,
    phase: Phase,
) {
    let dark = ctx.style().visuals.dark_mode;
    let color = |light: u32, night: u32| {
        let v = if dark { night } else { light };
        C::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
    };
    let bg = color(0xf4f5fc, 0x111420);
    let surface = color(0xffffff, 0x1c202f);
    let ink = color(0x191d36, 0xf2f3ff);
    let muted = color(0x596484, 0xadb6d1);
    let accent = color(0x5846db, 0xa99cff);
    let tint = color(0xefedff, 0x353054);
    let line = color(0xe4e7f3, 0x34394e);
    let (step, heading, percent, detail) = phase.details();

    eg::CentralPanel::default()
        .frame(eg::Frame::new().fill(bg))
        .show(ctx, |ui| {
            let canvas = ui.max_rect();
            let width = (canvas.width() - 48.).min(548.);
            let card = Rect::from_center_size(canvas.center(), vec2(width, 346.));
            let p = ui.painter();
            let left = card.left() + 32.;
            let right = card.right() - 32.;
            let y = |offset| card.top() + offset;
            let text = |at, anchor, value: &str, size, ink| {
                p.text(at, anchor, value, FontId::proportional(size), ink)
            };
            for i in (1..=12).rev() {
                p.rect_filled(
                    card.translate(vec2(0., 5.)).expand(i as f32),
                    22 + i,
                    C::from_black_alpha(if dark { 3 } else { 1 }),
                );
            }
            p.rect(
                card,
                22,
                surface,
                Stroke::new(1_f32, line),
                eg::StrokeKind::Inside,
            );
            p.image(
                logo,
                Rect::from_min_size(pos2(left, y(27.)), Vec2::splat(46.)),
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
                C::WHITE,
            );
            text(
                pos2(left + 60., y(37.)),
                Align2::LEFT_CENTER,
                "Updating Nexus",
                23.,
                ink,
            );
            let version = text(
                pos2(left + 60., y(64.)),
                Align2::LEFT_CENTER,
                &format!("v{current}"),
                13.,
                muted,
            );
            if let Some(next) = target {
                let a = version.right_center() + vec2(10., 0.);
                let stroke = Stroke::new(1.4_f32, muted);
                p.line_segment([a, a + vec2(13., 0.)], stroke);
                p.add(eg::Shape::line(
                    vec![a + vec2(9., -4.), a + vec2(13., 0.), a + vec2(9., 4.)],
                    stroke,
                ));
                text(
                    a + vec2(23., 0.),
                    Align2::LEFT_CENTER,
                    &format!("v{next}"),
                    13.,
                    accent,
                );
            }
            let separator = |offset| {
                p.line_segment(
                    [pos2(left, y(offset)), pos2(right, y(offset))],
                    Stroke::new(1_f32, line),
                )
            };
            separator(96.);
            text(pos2(left, y(130.)), Align2::LEFT_CENTER, heading, 18., ink);
            text(
                pos2(left, y(155.)),
                Align2::LEFT_CENTER,
                &detail,
                13.,
                muted,
            );
            if let Some(n) = percent {
                text(
                    pos2(right, y(141.)),
                    Align2::RIGHT_CENTER,
                    &format!("{n}%"),
                    32.,
                    accent,
                );
            }
            let bar = Rect::from_min_max(pos2(left, y(178.)), pos2(right, y(188.)));
            p.rect_filled(bar, 5, line);
            let fill = if let Some(n) = percent {
                Rect::from_min_size(
                    bar.min,
                    vec2(bar.width() * f32::from(n) / 100., bar.height()),
                )
            } else {
                let time = ctx.input(|i| i.time);
                let x = bar.left() + bar.width() * 0.36 * (1. - (time * 3.).cos() as f32);
                Rect::from_min_size(pos2(x, bar.top()), vec2(bar.width() * 0.28, bar.height()))
            };
            if fill.width() > 0. {
                p.rect_filled(fill, 5, accent);
            }
            let center =
                |i: usize| pos2(left + 35. + (right - left - 70.) * i as f32 / 3., y(227.));
            for (i, caption) in ["Download", "Verify", "Install", "Restart"]
                .iter()
                .enumerate()
            {
                let c = center(i);
                if i > 0 {
                    p.line_segment(
                        [center(i - 1) + vec2(19., 0.), c - vec2(19., 0.)],
                        Stroke::new(1.5_f32, if i <= step { accent } else { line }),
                    );
                }
                if i < step {
                    p.circle_filled(c, 11., color(0xe1f7f0, 0x18483e));
                    p.add(eg::Shape::line(
                        vec![c + vec2(-5., 0.), c + vec2(-1., 4.), c + vec2(5., -4.)],
                        Stroke::new(2_f32, color(0x087b61, 0x52e1bd)),
                    ));
                } else if i == step {
                    p.circle_filled(c, 15., tint);
                    p.circle_filled(c, 10., accent);
                    p.circle_filled(c, 4., surface);
                } else {
                    p.circle_stroke(c, 10.5, Stroke::new(1.5_f32, line));
                    text(c, Align2::CENTER_CENTER, &(i + 1).to_string(), 12., muted);
                }
                text(
                    c + vec2(0., 27.),
                    Align2::CENTER_CENTER,
                    caption,
                    13.,
                    if step == i { accent } else { muted },
                );
            }
            separator(282.);
            let hint = if step == 3 {
                "Nexus will reopen in a moment."
            } else {
                "Keep Nexus open. It will restart automatically."
            };
            text(
                pos2(card.center().x, y(313.)),
                Align2::CENTER_CENTER,
                hint,
                14.,
                muted,
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn displays_actual_progress_for_each_stage() {
        assert_eq!(Phase::Download(87, 100).details().2, Some(87));
        assert_eq!(Phase::Prepare.details().2, None);
        assert_eq!(Phase::Component(12).details().0, 1);
        assert_eq!(Phase::Install(72).details().0, 2);
        assert_eq!(Phase::Restart.details().0, 3);
    }
    #[test]
    fn update_card_fits_both_themes() {
        let ctx = eg::Context::default();
        for dark in [false, true] {
            ctx.set_visuals(if dark {
                eg::Visuals::dark()
            } else {
                eg::Visuals::light()
            });
            for phase in [
                Phase::Check,
                Phase::Download(87, 100),
                Phase::Verified,
                Phase::Prepare,
                Phase::Verify(55),
                Phase::Component(72),
                Phase::Install(100),
                Phase::Restart,
            ] {
                let screen = Rect::from_min_size(eg::Pos2::ZERO, vec2(815., 514.));
                let out = ctx.run(
                    eg::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ctx| {
                        draw(
                            ctx,
                            eg::TextureId::User(1),
                            "0.3.0-beta.14",
                            Some("0.3.0-beta.15"),
                            phase,
                        )
                    },
                );
                let mut labels = vec![];
                for item in out.shapes {
                    if let eg::Shape::Text(t) = item.shape {
                        let bounds = Rect::from_min_size(t.pos, t.galley.size());
                        assert!(screen.contains_rect(bounds));
                        assert!(
                            labels.iter().all(|r: &Rect| !r.intersects(bounds)),
                            "{}",
                            t.galley.text()
                        );
                        labels.push(bounds);
                    }
                }
                assert!(labels.len() >= 10);
            }
        }
    }
}
