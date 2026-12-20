//! Render assistant Markdown without changing the text used for history, copying or inference.
use super::*;
use eg::{text::LayoutJob, FontFamily, FontId, TextFormat};
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

fn bold_family() -> FontFamily {
    FontFamily::Name("Nexus bold".into())
}

// egui's strong() changes the color only. Use the platform's actual bold typeface.
pub(super) fn install_fonts(ctx: &eg::Context) {
    #[cfg(windows)]
    let path = PathBuf::from(std::env::var_os("WINDIR").unwrap_or_else(|| "C:\\Windows".into()))
        .join("Fonts/segoeuib.ttf");
    #[cfg(not(windows))]
    let path = PathBuf::from("/System/Library/Fonts/Supplemental/Arial Bold.ttf");
    if let Ok(data) = fs::read(path) {
        let mut defs = eg::FontDefinitions::default();
        let mut fallback = defs.families[&FontFamily::Proportional].clone();
        defs.font_data
            .insert("Nexus bold".into(), eg::FontData::from_owned(data).into());
        fallback.insert(0, "Nexus bold".into());
        defs.families.insert(bold_family(), fallback);
        ctx.set_fonts(defs);
    }
}

enum Block {
    Body {
        job: LayoutJob,
        depth: usize,
        quote: usize,
    },
    Code(String, String),
    Rule,
    Table(Vec<Vec<LayoutJob>>),
}
#[derive(Default)]
struct Inline {
    strong: usize,
    em: usize,
    strike: usize,
    heading: usize,
    header: bool,
    link: bool,
}
impl Inline {
    fn style(&self, visuals: &eg::Visuals, bold: bool, code: bool) -> TextFormat {
        let strong = self.strong > 0 || self.heading > 0 || self.header;
        let mut size = match self.heading {
            1 => 24.,
            2 => 21.,
            3 => 19.,
            _ => 16.,
        };
        let family = if code {
            size = 14.;
            FontFamily::Monospace
        } else if strong && bold {
            bold_family()
        } else {
            if strong {
                size += 1.;
            }
            FontFamily::Proportional
        };
        let color = if self.link {
            visuals.hyperlink_color
        } else if strong {
            visuals.strong_text_color()
        } else if visuals.dark_mode {
            C::from_rgb(222, 226, 238)
        } else {
            C::from_rgb(33, 39, 55)
        };
        TextFormat {
            font_id: FontId::new(size, family),
            color,
            italics: self.em > 0,
            background: if code {
                visuals.code_bg_color
            } else {
                C::TRANSPARENT
            },
            strikethrough: if self.strike > 0 {
                Stroke::new(1_f32, color)
            } else {
                Stroke::NONE
            },
            underline: if self.link {
                Stroke::new(1_f32, color)
            } else {
                Stroke::NONE
            },
            ..Default::default()
        }
    }
}

fn parse(text: &str, visuals: &eg::Visuals, bold: bool) -> Vec<Block> {
    let options =
        Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TABLES | Options::ENABLE_TASKLISTS;
    let mut blocks = vec![];
    let mut job = LayoutJob::default();
    let mut style = Inline::default();
    let mut lists: Vec<Option<u64>> = vec![];
    let mut quote = 0usize;
    let mut code: Option<(String, String)> = None;
    let mut table: Vec<Vec<LayoutJob>> = vec![];
    let mut links = Vec::new();
    for event in Parser::new_ext(text, options) {
        let mut flush = |job: &mut LayoutJob| {
            if !job.text.is_empty() {
                blocks.push(Block::Body {
                    job: std::mem::take(job),
                    depth: lists.len().saturating_sub(1),
                    quote,
                });
            }
        };
        match event {
            Event::Start(Tag::Strong) => style.strong += 1,
            Event::End(TagEnd::Strong) => style.strong -= 1,
            Event::Start(Tag::Emphasis) => style.em += 1,
            Event::End(TagEnd::Emphasis) => style.em -= 1,
            Event::Start(Tag::Strikethrough) => style.strike += 1,
            Event::End(TagEnd::Strikethrough) => style.strike -= 1,
            Event::Start(Tag::Heading { level, .. }) => {
                flush(&mut job);
                style.heading = level as usize;
            }
            Event::End(TagEnd::Heading(_)) => {
                flush(&mut job);
                style.heading = 0;
            }
            Event::Start(Tag::BlockQuote(_)) => {
                flush(&mut job);
                quote += 1;
            }
            Event::End(TagEnd::BlockQuote(_)) => {
                flush(&mut job);
                quote -= 1;
            }
            Event::Start(Tag::List(start)) => {
                flush(&mut job);
                lists.push(start);
            }
            Event::End(TagEnd::List(_)) => {
                flush(&mut job);
                lists.pop();
            }
            Event::Start(Tag::Item) => {
                let marker = match lists.last_mut() {
                    Some(Some(n)) => {
                        let label = format!("{n}.  ");
                        *n = n.saturating_add(1);
                        label
                    }
                    _ => "•  ".to_owned(),
                };
                job.append(&marker, 0., style.style(visuals, bold, false));
            }
            Event::End(TagEnd::Paragraph | TagEnd::Item | TagEnd::HtmlBlock) => flush(&mut job),
            Event::Start(Tag::CodeBlock(kind)) => {
                flush(&mut job);
                let lang = match kind {
                    CodeBlockKind::Fenced(v) => {
                        v.split_whitespace().next().unwrap_or("").to_owned()
                    }
                    _ => String::new(),
                };
                code = Some((lang, String::new()));
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some((lang, body)) = code.take() {
                    blocks.push(Block::Code(lang, body));
                }
            }
            Event::Start(Tag::TableHead | Tag::TableRow) => {
                style.header = matches!(event, Event::Start(Tag::TableHead));
                table.push(vec![]);
            }
            Event::End(TagEnd::TableHead) => style.header = false,
            Event::End(TagEnd::TableCell) => {
                if let Some(row) = table.last_mut() {
                    row.push(std::mem::take(&mut job));
                }
            }
            Event::End(TagEnd::Table) => blocks.push(Block::Table(std::mem::take(&mut table))),
            Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) => {
                links.push((job.text.len(), dest_url));
                style.link = true;
            }
            Event::End(TagEnd::Link | TagEnd::Image) => {
                if let Some((start, url)) = links.pop() {
                    if (url.starts_with("https://") || url.starts_with("http://"))
                        && job.text.get(start..) != Some(url.as_ref())
                    {
                        job.append(&format!(" ({url})"), 0., style.style(visuals, bold, false));
                    }
                }
                style.link = !links.is_empty();
            }
            Event::TaskListMarker(done) => job.append(
                if done { "[x] " } else { "[ ] " },
                0.,
                style.style(visuals, bold, false),
            ),
            Event::Text(s) | Event::Html(s) | Event::InlineHtml(s) => {
                if let Some((_, body)) = &mut code {
                    body.push_str(&s)
                } else {
                    job.append(&s, 0., style.style(visuals, bold, false));
                }
            }
            Event::Code(s) => job.append(&s, 0., style.style(visuals, bold, true)),
            Event::SoftBreak | Event::HardBreak => {
                job.append("\n", 0., style.style(visuals, bold, false))
            }
            Event::Rule => {
                flush(&mut job);
                blocks.push(Block::Rule);
            }
            _ => {}
        }
    }
    if !job.text.is_empty() {
        blocks.push(Block::Body {
            job,
            depth: 0,
            quote: 0,
        });
    }
    blocks
}

pub(super) fn show(ui: &mut Ui, text: &str) {
    if text.is_empty() {
        return;
    }
    let bold = ui.fonts(|f| f.families().contains(&bold_family()));
    for (i, block) in parse(text, ui.visuals(), bold).into_iter().enumerate() {
        match block {
            Block::Body { job, depth, quote } => {
                let offset = 16. * depth.min(6) as f32 + 12. * quote.min(4) as f32;
                let response = Frame::new()
                    .inner_margin(eg::Margin {
                        left: offset as i8,
                        ..Default::default()
                    })
                    .show(ui, |ui| {
                        ui.add(eg::Label::new(job).wrap().selectable(true));
                    })
                    .response;
                if quote > 0 {
                    ui.painter().vline(
                        response.rect.left() + 2.,
                        response.rect.y_range(),
                        Stroke::new(3_f32, ACC),
                    );
                }
            }
            Block::Code(lang, body) => {
                Frame::new()
                    .inner_margin(10)
                    .corner_radius(8)
                    .fill(ui.visuals().extreme_bg_color)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if !lang.is_empty() {
                            label(ui, lang);
                        }
                        eg::ScrollArea::horizontal()
                            .id_salt(("code", i))
                            .show(ui, |ui| {
                                ui.add(
                                    eg::Label::new(
                                        Text::new(body.trim_end_matches('\n')).monospace(),
                                    )
                                    .extend()
                                    .selectable(true),
                                );
                            });
                    });
            }
            Block::Rule => {
                ui.separator();
            }
            Block::Table(rows) => {
                eg::ScrollArea::horizontal()
                    .id_salt(("table", i))
                    .show(ui, |ui| {
                        eg::Grid::new(("cells", i))
                            .striped(true)
                            .max_col_width(240.)
                            .show(ui, |ui| {
                                for row in rows {
                                    for cell in row {
                                        ui.add(eg::Label::new(cell).wrap().selectable(true));
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn turkish_bullets_and_emphasis() {
        let blocks = parse(
            "* **Doğa ve Hayat:** Şehrin ışıkları\n* **Aşk:** *Özlem*\n\n**Ya da** bir _renk_.",
            &eg::Visuals::light(),
            true,
        );
        assert_eq!(blocks.len(), 3);
        let Block::Body { job, .. } = &blocks[0] else {
            panic!()
        };
        assert_eq!(job.text, "•  Doğa ve Hayat: Şehrin ışıkları");
        assert_eq!(job.sections[1].format.font_id.family, bold_family());
        assert_eq!(
            job.sections[2].format.font_id.family,
            FontFamily::Proportional
        );
        let Block::Body { job, .. } = &blocks[1] else {
            panic!()
        };
        assert!(job.sections.last().unwrap().format.italics);
    }
    #[test]
    fn code_is_literal_and_partial_output_is_safe() {
        let md="## Başlık\n\n1. ***Önemli***\n2. `**kod**`\n\n```rust\nlet x = 2 * 3;\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |";
        for (end, _) in md.char_indices() {
            parse(&md[..end], &eg::Visuals::dark(), false);
        }
        let blocks = parse(md, &eg::Visuals::dark(), true);
        assert!(matches!(&blocks[2],Block::Body{job,..} if job.text=="2.  **kod**"));
        assert!(
            matches!(&blocks[3],Block::Code(lang,code) if lang=="rust"&&code=="let x = 2 * 3;\n")
        );
        assert!(matches!(&blocks[4],Block::Table(rows) if rows.len()==2&&rows[0].len()==2));
    }
}
