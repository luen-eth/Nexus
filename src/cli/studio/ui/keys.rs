use super::*;
pub(super) struct KeyPanel {
    name: String,
    hours: u32,
    pub(super) fresh: Option<String>,
    note: String,
}
impl Default for KeyPanel {
    fn default() -> Self {
        Self {
            name: String::new(),
            hours: 720,
            fresh: None,
            note: String::new(),
        }
    }
}
impl KeyPanel {
    pub(super) fn confirm(&mut self, ctx: &eg::Context) {
        let Some(key) = &self.fresh else { return };
        let mut done = false;
        eg::Modal::new("save-key".into()).show(ctx,|ui|{
 ui.set_max_width(440.);
 title(ui,"Save your API key");
 label(ui,"Copy it now. Only the hash is saved and the key cannot be recovered after closing.");
 ui.monospace(format!("{}…{}",&key[..7],&key[key.len()-4..]));
 if primary(ui,"Copy new key"){ui.ctx().copy_text(key.clone());self.note="New key copied".into();}
 label(ui,&self.note);
 done=ui.button("I have saved my key · Close").clicked();
 });
        if done {
            self.fresh = None;
            self.note.clear();
        }
    }

    pub(super) fn show(&mut self, ui: &mut Ui, home: &Path, keys: &api::Keys) {
        ui.horizontal_wrapped(|ui| {
            title(ui, "API keys");
            right(ui, |ui| {
                if ui
                    .button("Copy admin key")
                    .on_hover_text(
                        "Separate management key. Rotates on launch unless NEXUS_ADMIN_KEY is set.",
                    )
                    .clicked()
                {
                    ui.ctx().copy_text(keys.admin.clone());
                    self.note = "Admin key copied".into();
                }
            });
        });
        let list = match access::List::read(home) {
            Ok(l) => l,
            Err(e) => {
                ui.label(format!("Cannot read API keys • {e}"));
                return;
            }
        };
        if !keys.user.is_empty() {
            label(ui, "NEXUS_API_KEY is active alongside generated keys.");
            if ui.button("Copy environment key").clicked() {
                ui.ctx().copy_text(keys.user.clone());
                self.note = "Environment key copied".into();
            }
        } else if !list.protected {
            label(
                ui,
                "Local requests need no key. Generating a key enables authentication immediately.",
            );
        } else if list.entries.is_empty() {
            label(
                ui,
                "Access locked. Generate a new key or allow local requests without a key.",
            );
            if ui.button("Allow local access without a key").clicked() {
                self.note = match access::List::allow_local(home) {
                    Ok(()) => "Local access enabled".into(),
                    Err(e) => e.to_string(),
                };
            }
        } else {
            label(ui, "API key required. Expired keys no longer grant access.");
        }
        label(ui, "LAN and admin requests always require a key.");
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            ui.add(
                eg::TextEdit::singleline(&mut self.name)
                    .hint_text("Key name")
                    .char_limit(64)
                    .desired_width(175.),
            );
            ui.label("Expires in");
            let times = [
                (1, "1 hour"),
                (24, "1 day"),
                (168, "7 days"),
                (720, "30 days"),
                (2160, "90 days"),
                (8760, "365 days"),
            ];
            eg::ComboBox::from_id_salt("key-expiry")
                .selected_text(times.iter().find(|t| t.0 == self.hours).unwrap().1)
                .show_ui(ui, |ui| {
                    for (hours, text) in times {
                        ui.selectable_value(&mut self.hours, hours, text);
                    }
                });
            if ui
                .add_enabled_ui(self.fresh.is_none() && !self.name.trim().is_empty(), |ui| {
                    primary(ui, "Generate key")
                })
                .inner
            {
                match access::List::generate(home, &self.name, self.hours) {
                    Ok(key) => {
                        self.name.clear();
                        self.fresh = Some(key);
                        self.note.clear();
                    }
                    Err(e) => self.note = e.to_string(),
                }
            }
        });
        let now = chrono::Utc::now().timestamp();
        for key in list.entries {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong(&key.name);
                let date = chrono::DateTime::from_timestamp(key.expires, 0)
                    .map(|d| {
                        d.with_timezone(&chrono::Local)
                            .format("%Y-%m-%d %H:%M")
                            .to_string()
                    })
                    .unwrap_or_default();
                label(
                    ui,
                    format!(
                        "{}  {date}",
                        if key.expires > now {
                            "Expires"
                        } else {
                            "Expired"
                        }
                    ),
                );
                right(ui, |ui| {
                    if ui
                        .button(if key.expires > now {
                            "Revoke"
                        } else {
                            "Remove"
                        })
                        .clicked()
                    {
                        self.note = match key.revoke(home) {
                            Ok(()) => {
                                self.fresh = None;
                                format!("Removed {}", key.name)
                            }
                            Err(e) => e.to_string(),
                        };
                    }
                });
            });
        }
        if !self.note.is_empty() {
            label(ui, &self.note);
        }
    }
}
