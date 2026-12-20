use super::*;

pub(super) struct Download {
    pub repo: String,
    file: String,
    total: u64,
    done: u64,
    last: Instant,
    rate: f64,
    cached: bool,
}

fn amount(bytes: f64) -> String {
    if bytes >= 1e9 {
        format!("{:.2} GB", bytes / 1e9)
    } else if bytes >= 1e6 {
        format!("{:.1} MB", bytes / 1e6)
    } else if bytes >= 1e3 {
        format!("{:.0} KB", bytes / 1e3)
    } else {
        format!("{bytes:.0} B")
    }
}

fn remaining(seconds: f64) -> String {
    let n = seconds.ceil() as u64;
    match n {
        0..=59 => format!("{n}s"),
        60..=3599 => format!("{}m {:02}s", n / 60, n % 60),
        _ => format!("{}h {:02}m", n / 3600, n / 60 % 60),
    }
}

impl Download {
    pub fn new(repo: String, file: String, total: u64) -> Self {
        Self {
            repo,
            file,
            total,
            done: 0,
            last: Instant::now(),
            rate: 0.,
            cached: false,
        }
    }

    pub fn update(&mut self, file: String, done: u64, cached: bool, now: Instant) {
        self.file = file;
        self.cached = cached;
        let dt = now.saturating_duration_since(self.last).as_secs_f64();
        let done = done.min(self.total);
        if done > self.done && dt > 0. {
            let sample = (done - self.done) as f64 / dt;
            self.rate = if self.rate == 0. || dt > 5. {
                sample
            } else {
                self.rate + (sample - self.rate) * (1. - (-dt / 2.).exp())
            };
            self.last = now;
            self.done = done;
        }
    }

    fn percentage(&self) -> String {
        let pct = self.done as f64 * 100. / self.total.max(1) as f64;
        if self.done == 0 {
            "0%".into()
        } else if pct < 0.01 {
            "<0.01%".into()
        } else if pct < 1. {
            format!("{pct:.2}%")
        } else if self.done < self.total {
            format!("{:.1}%", pct.min(99.9))
        } else {
            "100%".into()
        }
    }

    fn status(&self) -> String {
        if self.cached {
            return "Checking local files…".into();
        }
        if self.done == self.total {
            return "Verifying download…".into();
        }
        if self.last.elapsed().as_secs() > 5 {
            return "Waiting for data…".into();
        }
        if self.rate == 0. {
            return "Connecting…".into();
        }
        format!(
            "{}/s    •    ~{} left",
            amount(self.rate),
            remaining((self.total - self.done) as f64 / self.rate)
        )
    }

    pub fn show(&self, ui: &mut Ui) {
        let dark = ui.visuals().dark_mode;
        let accent = if dark {
            C::from_rgb(170, 160, 255)
        } else {
            ACC
        };
        panel(ui, |ui| {
            ui.horizontal(|ui| {
                brand::show(ui, Path::new(&self.file), &self.repo);
                let width = (ui.available_width() - 108.).max(80.);
                ui.allocate_ui_with_layout(
                    Vec2::new(width, 30.),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.spacing_mut().item_spacing.y = 3.;
                        let model = self.repo.rsplit('/').next().unwrap_or(&self.repo);
                        ui.add(eg::Label::new(Text::new(model).strong().size(16.)).truncate())
                            .on_hover_text(&self.repo);
                        ui.add(
                            eg::Label::new(Text::new(&self.file).size(12.).color(if dark {
                                SOFT
                            } else {
                                C::from_rgb(84, 95, 122)
                            }))
                            .truncate(),
                        )
                        .on_hover_text(&self.file);
                    },
                );
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), 36.),
                    Layout::right_to_left(Align::Center),
                    |ui| {
                        ui.label(
                            Text::new(self.percentage())
                                .strong()
                                .size(22.)
                                .color(accent),
                        );
                    },
                );
            });
            let (track, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 7.), eg::Sense::hover());
            ui.painter().rect_filled(
                track,
                4.,
                if dark {
                    C::from_rgb(57, 60, 83)
                } else {
                    C::from_rgb(234, 232, 251)
                },
            );
            if self.done > 0 {
                let width = track.width() * (self.done as f32 / self.total.max(1) as f32);
                ui.painter().rect_filled(
                    eg::Rect::from_min_size(track.min, Vec2::new(width.max(3.), track.height())),
                    4.,
                    accent,
                );
            }
            ui.horizontal(|ui| {
                ui.label(
                    Text::new(if self.cached {
                        "Verifying"
                    } else {
                        "Downloading"
                    })
                    .color(accent)
                    .strong()
                    .size(13.),
                );
                label(
                    ui,
                    format!(
                        "{} / {}",
                        amount(self.done as f64),
                        amount(self.total as f64)
                    ),
                );
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), 18.),
                    Layout::right_to_left(Align::Center),
                    |ui| label(ui, self.status()),
                );
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn card_fits_narrow_workspace_in_both_themes() {
        let ctx = eg::Context::default();
        let mut d = Download::new(
            "unsloth/gemma-4-E2B-it-GGUF".into(),
            "a".into(),
            3_106_700_000,
        );
        d.update(
            "long-filename-".repeat(32),
            4_400_000,
            false,
            d.last + Duration::from_secs(1),
        );
        for style in [eg::Visuals::light(), eg::Visuals::dark()] {
            ctx.set_visuals(style);
            let input = eg::RawInput {
                screen_rect: Some(eg::Rect::from_min_size(
                    eg::Pos2::ZERO,
                    eg::vec2(580., 220.),
                )),
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                eg::CentralPanel::default().show(ctx, |ui| {
                    let width = ui.available_width();
                    let card = ui.vertical(|ui| d.show(ui)).response.rect;
                    assert!(card.width() <= width + 1.);
                    assert!(card.height() <= 160., "{:?}", card);
                });
            });
        }
    }
    #[test]
    fn progress_for_small_fraction_and_multiple_files() {
        let mut d = Download::new("repo".into(), "a".into(), 3_106_700_000);
        assert_eq!(d.status(), "Connecting…");
        d.update(
            "a".into(),
            4_400_000,
            false,
            d.last + Duration::from_secs(1),
        );
        assert_eq!(d.percentage(), "0.14%");
        assert_eq!(d.status(), "4.4 MB/s    •    ~11m 46s left");
        d.update(
            "b".into(),
            d.total - 1,
            false,
            d.last + Duration::from_secs(1),
        );
        assert_eq!(d.percentage(), "99.9%");
        d.update("b".into(), d.total, false, d.last + Duration::from_secs(1));
        assert_eq!(d.status(), "Verifying download…");
        assert_eq!(d.percentage(), "100%");
        d.cached = true;
        assert!(!d.status().contains("/s"));
    }
}
