use eframe::egui::{self as eg, Color32, Vec2};
use std::path::Path;

struct Brand {
    name: &'static str,
    png: &'static [u8],
    prefixes: &'static [&'static str],
}

macro_rules! brand {
    ($name:literal, $file:literal, $($key:literal),+) => {
        Brand {
            name: $name,
            png: include_bytes!(concat!("../../../assets/model-icons/", $file, ".png")),
            prefixes: &[$($key),+],
        }
    };
}

static BRANDS: &[Brand] = &[
    brand!("Alibaba", "alibaba", "wan", "wanai"),
    brand!("Liquid AI", "liquid", "lfm", "liquidai"),
    brand!("BAAI", "baai", "bge", "baai"),
    brand!("Hugging Face", "huggingface", "smollm", "smolvlm"),
    brand!("Qwen", "qwen", "qwen", "qwq"),
    brand!("OpenAI", "openai", "whisper", "openai", "gpt-oss"),
    brand!("Ultralytics", "ultralytics", "yolo", "yolov", "ultralytics"),
    brand!(
        "Microsoft",
        "microsoft",
        "speech-t5",
        "speecht5",
        "phi",
        "microsoft"
    ),
    brand!(
        "Stability AI",
        "stability",
        "stable-diffusion",
        "sdxl",
        "stabilityai"
    ),
    brand!("Meta", "meta", "llama", "meta-llama", "muse-glimmer"),
    brand!("PrismML", "prism", "bonsai", "prism-ml"),
    brand!("DeepSeek", "deepseek", "deepseek"),
    brand!("Gemma", "gemma", "gemma", "paligemma"),
    brand!(
        "Mistral AI",
        "mistral",
        "mistral",
        "mixtral",
        "ministral",
        "codestral",
        "pixtral"
    ),
    brand!("Cohere", "cohere", "cohere", "command-r"),
    brand!("Z.ai", "chatglm", "chatglm", "glm"),
    brand!("NVIDIA", "nvidia", "nemotron", "nvidia"),
    brand!("Google", "google", "google", "flan-t5"),
];

fn identify(value: &str) -> Option<&'static Brand> {
    let lower = value.to_ascii_lowercase().replace('_', "-");
    for (i, c) in lower.char_indices() {
        if !c.is_ascii_alphabetic() || (i > 0 && lower.as_bytes()[i - 1].is_ascii_alphanumeric()) {
            continue;
        }
        if let Some(brand) = BRANDS.iter().find(|brand| {
            brand.prefixes.iter().any(|key| {
                lower[i..]
                    .strip_prefix(key)
                    .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphabetic()))
            })
        }) {
            return Some(brand);
        }
    }
    None
}

fn resolve(path: &Path, id: &str) -> Option<&'static Brand> {
    path.iter()
        .rev()
        .take(2)
        .filter_map(|part| part.to_str())
        .find_map(identify)
        .or_else(|| id.split('@').next()?.rsplit('/').find_map(identify))
}

pub fn show(ui: &mut eg::Ui, path: &Path, id: &str) {
    show_sized(ui, path, id, 30.);
}
pub fn show_sized(ui: &mut eg::Ui, path: &Path, id: &str, size: f32) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), eg::Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    if let Some(brand) = resolve(path, id) {
        let key = eg::Id::new(("model-logo", brand.name));
        let texture = ui
            .ctx()
            .data(|d| d.get_temp::<eg::TextureHandle>(key))
            .or_else(|| {
                let icon = eframe::icon_data::from_png_bytes(brand.png).ok()?;
                let pixels = eg::ColorImage::from_rgba_unmultiplied(
                    [icon.width as usize, icon.height as usize],
                    &icon.rgba,
                );
                let handle = ui
                    .ctx()
                    .load_texture(brand.name, pixels, eg::TextureOptions::LINEAR);
                ui.ctx().data_mut(|d| d.insert_temp(key, handle.clone()));
                Some(handle)
            });
        if let Some(texture) = texture {
            ui.painter().rect_filled(rect, 7., Color32::WHITE);
            eg::Image::new(&texture).paint_at(ui, rect.shrink(3.));
            response.on_hover_text(brand.name);
            return;
        }
    }
    let initials = id
        .rsplit('/')
        .next()
        .unwrap_or(id)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .take(2)
        .collect::<String>()
        .to_uppercase();
    ui.painter()
        .rect_filled(rect, 7., Color32::from_rgb(88, 76, 196));
    ui.painter().text(
        rect.center(),
        eg::Align2::CENTER_CENTER,
        if initials.is_empty() { "?" } else { &initials },
        eg::FontId::proportional(size * 13. / 30.),
        Color32::WHITE,
    );
    response.on_hover_text(id);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_and_aliases() {
        for entry in super::super::hub::catalog() {
            let id = entry.id.as_str();
            assert!(resolve(Path::new(""), id).is_some(), "{id}");
        }
        for brand in BRANDS {
            eframe::icon_data::from_png_bytes(brand.png).unwrap();
        }
        assert_eq!(
            resolve(Path::new("SmolLM2.gguf"), "cuda").unwrap().name,
            "Hugging Face"
        );
        assert_eq!(
            resolve(Path::new("bge-base/model.xml"), "lfm")
                .unwrap()
                .name,
            "BAAI"
        );
        assert_eq!(
            resolve(Path::new(""), "OpenVINO/LFM2.5-1B").unwrap().name,
            "Liquid AI"
        );
        for (name, brand) in [
            ("Bonsai-27B", "PrismML"),
            ("Muse-Glimmer-1.5", "Meta"),
            ("NVIDIA-Nemotron-3", "NVIDIA"),
            ("gpt-oss-20b", "OpenAI"),
            ("Qwen3.7-Max", "Qwen"),
            ("Gemma-4-E2B", "Gemma"),
        ] {
            assert_eq!(identify(name).unwrap().name, brand);
        }
        assert!(identify("philosophy").is_none());
    }
}
