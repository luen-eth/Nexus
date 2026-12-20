use super::*;
use std::io::Write;

#[derive(Serialize, Deserialize)]
pub(super) struct Conversation {
    pub id: String,
    pub updated: i64,
    pub messages: Messages,
    #[serde(skip)]
    pub input: String,
    #[serde(default)]
    pub thinking: u32,
    #[serde(skip)]
    pub attachment: Option<capabilities::Attachment>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub thumbnails: std::collections::BTreeMap<usize, capabilities::Thumbnail>,
    #[serde(skip)]
    pub scroll_to_latest: bool,
    #[serde(default)]
    pub endings: Vec<Finish>,
}
impl Default for Conversation {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            updated: 0,
            messages: Vec::new(),
            input: String::new(),
            thinking: 0,
            attachment: None,
            thumbnails: Default::default(),
            scroll_to_latest: false,
            endings: Vec::new(),
        }
    }
}
impl Conversation {
    pub fn prompt_messages(&self) -> Vec<Value> {
        self.messages
            .chunks(2)
            .enumerate()
            .filter(|(i, pair)| {
                pair.len() == 1
                    || (!matches!(self.endings.get(*i), Some(Finish::Failed))
                        && !pair[1].1.trim().is_empty())
            })
            .flat_map(|(_, pair)| pair.iter())
            .map(|(role, text, _)| json!({"role":role,"content":text}))
            .collect()
    }
    fn title(&self) -> String {
        let source = self
            .messages
            .first()
            .map(|m| m.1.as_str())
            .unwrap_or(&self.input);
        let name = source
            .split_whitespace()
            .take(25)
            .collect::<Vec<_>>()
            .join(" ");
        if self.messages.is_empty() {
            format!("Draft · {name}")
        } else {
            name.chars().take(90).collect()
        }
    }
    fn empty(&self) -> bool {
        self.messages.is_empty() && self.input.trim().is_empty() && self.attachment.is_none()
    }
    fn save(&self, home: &Path, model: &str) -> Result<()> {
        if self.messages.is_empty() {
            return Ok(());
        }
        let folder = home.join("chats");
        fs::create_dir_all(&folder)?;
        let mut tmp = tempfile::NamedTempFile::new_in(&folder)?;
        serde_json::to_writer(&mut tmp, &(model, self))?;
        tmp.flush()?;
        tmp.persist(folder.join(format!("{}.json", self.id)))?;
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct History {
    entries: Vec<(String, Conversation)>,
    last: std::collections::HashMap<String, String>,
    delete: Option<String>,
    warning: bool,
    remembered: Option<(String, String)>,
}
impl History {
    pub fn open(home: &Path) -> Self {
        let mut h = Self::default();
        let dir = home.join("chats");
        let files = match fs::read_dir(dir) {
            Ok(f) => f,
            Err(e) => {
                h.warning = e.kind() != std::io::ErrorKind::NotFound;
                return h;
            }
        };
        for file in files {
            let Ok(file) = file else {
                h.warning = true;
                continue;
            };
            let path = file.path();
            if path.extension().is_none_or(|v| v != "json") {
                continue;
            }
            let Ok((model, mut chat)) = (|| -> Result<(String, Conversation)> {
                Ok(serde_json::from_reader(std::io::BufReader::new(
                    fs::File::open(&path)?,
                ))?)
            })() else {
                h.warning = true;
                continue;
            };
            if uuid::Uuid::parse_str(&chat.id).is_err()
                || path.file_stem() != Some(std::ffi::OsStr::new(&chat.id))
                || chat.messages.is_empty()
                || chat.messages.len() % 2 != 0
            {
                h.warning = true;
                continue;
            }
            // An interrupted request may have been saved before its answer arrived.
            chat.endings
                .resize(chat.messages.len() / 2, Finish::Stopped);
            h.entries.push((model, chat));
        }
        // Directory order is arbitrary. Rebuild the per-model index on every start,
        // including upgrades from versions that only persisted individual chats.
        h.entries
            .sort_by(|(_, a), (_, b)| (a.updated, &a.id).cmp(&(b.updated, &b.id)));
        for (model, chat) in &h.entries {
            h.last.insert(model.clone(), chat.id.clone());
        }
        h
    }
    pub fn resume(home: &Path) -> (Self, String, Conversation) {
        let mut history = Self::open(home);
        let saved = fs::read(home.join("chat-session.json"))
            .ok()
            .and_then(|data| serde_json::from_slice::<(String, String)>(&data).ok());
        let active = saved.as_ref().and_then(|(model, id)| {
            history
                .entries
                .iter()
                .position(|(name, chat)| name == model && &chat.id == id)
        });
        let (model, chat) = if let Some((name, _)) = saved.as_ref().filter(|(_, id)| id.is_empty())
        {
            // An explicit New chat must stay empty after a restart.
            (name.clone(), Conversation::default())
        } else if let Some(index) = active {
            history.entries.swap_remove(index)
        } else {
            history.entries.pop().unwrap_or_default()
        };
        history.last.remove(&model);
        history.remembered = saved;
        (history, model, chat)
    }
    pub fn remember(&mut self, home: &Path, model: &str, chat: &Conversation) -> Result<()> {
        let id = if chat.messages.is_empty() {
            ""
        } else {
            chat.id.as_str()
        };
        if model.is_empty()
            || self
                .remembered
                .as_ref()
                .is_some_and(|(m, c)| m == model && c == id)
        {
            return Ok(());
        }
        let mut file = tempfile::NamedTempFile::new_in(home)?;
        serde_json::to_writer(&mut file, &(model, id))?;
        file.flush()?;
        file.persist(home.join("chat-session.json"))?;
        self.remembered = Some((model.to_owned(), id.to_owned()));
        Ok(())
    }
    pub fn archive(&mut self, current: &mut Conversation, model: &str) {
        self.last.remove(model);
        let chat = std::mem::take(current);
        if !chat.empty() {
            self.entries.push((model.to_owned(), chat));
        }
    }
    pub fn switch(&mut self, current: &mut Conversation, old: &str, new: &str) {
        if old == new {
            return;
        }
        let next = self.last.remove(new);
        self.park(current, old);
        if let Some(i) = self
            .entries
            .iter()
            .position(|(_, c)| Some(&c.id) == next.as_ref())
        {
            *current = self.entries.swap_remove(i).1;
        }
    }
    fn park(&mut self, current: &mut Conversation, model: &str) {
        let id = current.id.clone();
        self.archive(current, model);
        self.last.insert(model.to_owned(), id);
    }
    fn select(&mut self, id: &str, current: &mut Conversation, model: &mut String) {
        if let Some(i) = self.entries.iter().position(|(_, c)| c.id == id) {
            let (name, chat) = self.entries.swap_remove(i);
            self.park(current, model);
            *current = chat;
            *model = name;
        }
    }
}
impl App {
    pub(super) fn save_chat(&mut self) {
        if let Err(e) = self.conversation.save(&self.db.home, &self.selection) {
            self.error_popup = format!("Chat not saved · {e}");
        }
    }
    pub(super) fn chat_sidebar(&mut self, ui: &mut Ui) {
        ui.separator();
        let total = self.history.entries.len() + usize::from(!self.conversation.empty());
        ui.horizontal(|ui| {
            ui.label(
                Text::new(format!("CHAT HISTORY  ·  {total}"))
                    .size(11.)
                    .color(SOFT),
            )
            .on_hover_text("Saved on this computer. Right-click a conversation to delete it.");
        });
        if self.history.warning {
            ui.label(
                Text::new("Some chats could not be read")
                    .color(SOFT)
                    .size(12.),
            );
        }
        let mut rows: Vec<_> = self.history.entries.iter().map(|(m, c)| (m, c)).collect();
        if !self.conversation.empty() {
            rows.push((&self.selection, &self.conversation));
        }
        rows.sort_by_key(|(_, c)| std::cmp::Reverse(c.updated));
        let mut open = None;
        let mut delete = None;
        let height = (ui.available_height() - 82.).max(36.);
        eg::ScrollArea::vertical()
            .id_salt("saved chats")
            .max_height(height)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.;
                if rows.is_empty() {
                    ui.label(Text::new("No conversations yet").size(12.).color(SOFT));
                }
                for (model, chat) in rows {
                    let active = chat.id == self.conversation.id;
                    let (rect, response) = ui.allocate_exact_size(
                        eg::vec2(ui.available_width(), 46.),
                        eg::Sense::click(),
                    );
                    let p = ui.painter();
                    if active || response.hovered() {
                        p.rect_filled(
                            rect,
                            8,
                            if active {
                                C::from_rgb(55, 52, 107)
                            } else {
                                C::from_rgb(39, 44, 73)
                            },
                        );
                    }
                    if !ui.is_rect_visible(rect) {
                        continue;
                    }
                    let name = chat.title();
                    let subtitle = chat_header::title_for(model);
                    let painter = p.with_clip_rect(rect.shrink(6.).intersect(ui.clip_rect()));
                    for (title, y, size, ink) in
                        [(&name, 13., 13., C::WHITE), (&subtitle, 32., 11., SOFT)]
                    {
                        let mut job = eg::text::LayoutJob::simple_singleline(
                            title.clone(),
                            eg::FontId::proportional(size),
                            ink,
                        );
                        job.wrap.max_width = rect.width() - 18.;
                        job.wrap.max_rows = 1;
                        job.wrap.break_anywhere = true;
                        let line = ui.fonts(|f| f.layout_job(job));
                        painter.galley(
                            rect.left_top() + eg::vec2(9., y - line.size().y / 2.),
                            line,
                            ink,
                        );
                    }
                    let response = response
                        .on_hover_cursor(eg::CursorIcon::PointingHand)
                        .on_hover_text(format!("{name}\n{model}\nRight-click to delete"));
                    if !self.busy && !self.chat_transition {
                        if response.clicked() && (!active || self.picking_chat) {
                            open = Some(chat.id.clone());
                        }
                        response.context_menu(|ui| {
                            if ui.button("Delete chat…").clicked() {
                                delete = Some(chat.id.clone());
                                ui.close_menu();
                            }
                        });
                    }
                }
            });
        if let Some(id) = open {
            self.picking_chat = false;
            self.history
                .select(&id, &mut self.conversation, &mut self.selection);
        }
        if delete.is_some() {
            self.history.delete = delete;
        }
        if let Some(id) = self.history.delete.clone() {
            eg::Modal::new("delete chat".into()).show(ui.ctx(), |ui| {
                title(ui, "Delete this conversation?");
                label(ui, "This removes the local copy permanently.");
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        self.history.delete = None;
                    }
                    if ui
                        .add_enabled(!self.busy, Button::new("Delete chat"))
                        .clicked()
                    {
                        self.history.delete = None;
                        if let Err(e) =
                            fs::remove_file(self.db.home.join("chats").join(format!("{id}.json")))
                        {
                            if e.kind() != std::io::ErrorKind::NotFound {
                                self.error_popup = format!("Could not delete chat · {e}");
                                return;
                            }
                        }
                        self.history.entries.retain(|(_, c)| c.id != id);
                        self.history.last.retain(|_, value| value != &id);
                        if self.conversation.id == id {
                            self.conversation = Default::default();
                        }
                    }
                });
            });
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_turns_stay_visible_but_never_enter_the_next_prompt() {
        let chat = Conversation {
            messages: vec![
                ("user".into(), "first".into(), None),
                ("assistant".into(), "answer".into(), None),
                ("user".into(), "failed question".into(), None),
                ("assistant".into(), "MAX_PROMPT_LEN".into(), None),
                ("user".into(), "next".into(), None),
            ],
            endings: vec![Finish::Complete, Finish::Failed],
            ..Default::default()
        };
        let prompt = chat.prompt_messages();
        assert_eq!(prompt.len(), 3);
        assert_eq!(prompt[2]["content"], "next");
        assert_eq!(chat.messages.len(), 5);
    }
    #[test]
    fn new_chat_and_restart_keep_separate_threads() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let home = dir.path();
        let mut h = History::open(home);
        let mut chat = Conversation::default();
        let first = chat.id.clone();
        let mut model = "local".to_owned();
        for question in ["first", "second"] {
            chat.messages = vec![
                ("user".into(), question.into(), None),
                ("assistant".into(), "answer".into(), Some(42.)),
            ];
            chat.save(home, &model)?;
            chat.endings.push(Finish::Complete);
            chat.input = "unsent".into();
            chat.save(home, &model)?;
            h.archive(&mut chat, &model);
            assert!(chat.empty());
        }
        h.archive(&mut chat, &model);
        assert_eq!(h.entries.len(), 2);
        h.select(&first, &mut chat, &mut model);
        assert_eq!(chat.messages[0].1, "first");
        assert_eq!(chat.input, "unsent");
        let mut h = History::open(home);
        assert_eq!(h.entries.len(), 2);
        let mut chat = Conversation::default();
        h.select(&first, &mut chat, &mut model);
        assert_eq!(chat.messages[1].2, Some(42.));
        assert_eq!(chat.endings, [Finish::Complete]);
        assert!(chat.input.is_empty());
        Ok(())
    }
    #[test]
    fn resume_after_upgrade_restores_old_records_and_latest_per_model() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let dir = home.join("chats");
        fs::create_dir(&dir)?;
        let mut ids = vec![];
        for (model, updated) in [("b", 30), ("a", 10), ("a", 20)] {
            let id = uuid::Uuid::new_v4().to_string();
            let legacy = json!([model,{"id":id,"updated":updated,"messages":[["user","test",null],["assistant","answer",12.0]],"endings":["Complete"]}]);
            fs::write(dir.join(format!("{id}.json")), serde_json::to_vec(&legacy)?)?;
            ids.push(id);
        }
        let (mut h, mut model, mut chat) = History::resume(home);
        assert_eq!(chat.id, ids[0]);
        assert_eq!(h.entries.len(), 2);
        assert_eq!(chat.thinking, 0);
        h.switch(&mut chat, &model, "a");
        model = "a".into();
        assert_eq!(chat.id, ids[2]);
        h.select(&ids[1], &mut chat, &mut model);
        h.remember(home, &model, &chat)?;
        let (mut h, model, mut chat) = History::resume(home);
        assert_eq!(chat.id, ids[1]);
        assert_eq!(h.entries.len(), 2);
        h.archive(&mut chat, &model);
        h.remember(home, &model, &chat)?;
        let (h, model, chat) = History::resume(home);
        assert!(chat.empty());
        assert_eq!(model, "a");
        assert_eq!(h.entries.len(), 3);
        assert!(!h.last.contains_key("a"));
        fs::write(home.join("chat-session.json"), b"broken")?;
        assert_eq!(History::resume(home).2.id, ids[0]);
        Ok(())
    }
    #[test]
    #[ignore = "Read-only check of an explicitly selected local Nexus history"]
    fn verify_local_history() -> Result<()> {
        let home = PathBuf::from(std::env::var("NEXUS_TEST_CHAT_HOME")?);
        let count = fs::read_dir(home.join("chats"))?
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .count();
        let (h, _, chat) = History::resume(&home);
        ensure!(
            !h.warning
                && count > 0
                && h.entries.len() + usize::from(!chat.messages.is_empty()) == count,
            "Failed to account for all history files"
        );
        println!("Restored {count} conversations");
        Ok(())
    }
    #[test]
    fn damaged_record_does_not_hide_other_chats() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = Conversation::default();
        c.messages = vec![
            ("user".into(), "hi".into(), None),
            ("assistant".into(), "".into(), None),
        ];
        c.save(dir.path(), "test")?;
        fs::write(dir.path().join("chats/bad.json"), "{")?;
        let h = History::open(dir.path());
        assert!(h.warning);
        assert_eq!(h.entries.len(), 1);
        assert_eq!(h.entries[0].1.endings, [Finish::Stopped]);
        Ok(())
    }
}
