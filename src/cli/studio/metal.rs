//! Apple GPU inference with a resident GGUF and a fresh context per request.
use super::*;
use llama_cpp_2::{
    context::params::LlamaContextParams,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaChatMessage, LlamaModel},
    sampling::LlamaSampler,
    LlamaBackendDevice,
};
use nexus::tokenizer::exact::llama_backend;
use std::num::NonZeroU32;

pub fn device() -> Option<LlamaBackendDevice> {
    let backend = llama_backend().ok()?;
    if !backend.supports_gpu_offload() {
        return None;
    }
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        // ggml 0.1.161 registers the Apple backend as MTL.
        .find(|d| d.backend.eq_ignore_ascii_case("MTL") || d.backend.eq_ignore_ascii_case("Metal"))
}

pub struct Model(LlamaModel);

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let gpu = device().context("No Metal device available to llama.cpp")?;
        let params = LlamaModelParams::default()
            .with_devices(&[gpu.index])?
            .with_n_gpu_layers(i32::MAX as u32);
        Self::open(path, &params)
    }

    fn open(path: &Path, params: &LlamaModelParams) -> Result<Self> {
        let backend = llama_backend().map_err(anyhow::Error::msg)?;
        let model = LlamaModel::load_from_file(backend, path, params)?;
        ensure!(
            model.n_layer() > 0 && model.n_vocab() > 0 && model.n_ctx_train() > 0,
            "Expected a text generation model"
        );
        Ok(Self(model))
    }

    pub fn infer(&self, v: &Value, mut emit: impl FnMut(&str) -> bool) -> Result<Value> {
        let model = &self.0;
        let prompt = if let Some(messages) = v["messages"].as_array() {
            let chat = messages
                .iter()
                .map(|m| -> Result<_> {
                    Ok(LlamaChatMessage::new(
                        m["role"].as_str().context("Missing role")?.into(),
                        m["content"]
                            .as_str()
                            .context("Expected text content")?
                            .into(),
                    )?)
                })
                .collect::<Result<Vec<_>>>()?;
            model.apply_chat_template(&model.chat_template(None)?, &chat, true)?
        } else {
            v["prompt"]
                .as_str()
                .context("Expected a text prompt")?
                .to_owned()
        };
        let vocab = model.vocab();
        let ctx_size = model.n_ctx_train().min(4096);
        ensure!(prompt.len() <= 256 * 1024, "Prompt exceeds 256 KiB");
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        ensure!(
            !tokens.is_empty() && tokens.len() < ctx_size as usize,
            "Prompt must leave space for generation in the {ctx_size}-token context"
        );
        let count = (v["max_tokens"].as_u64().unwrap_or(128).clamp(1, 2048) as usize)
            .min(ctx_size as usize - tokens.len());
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(ctx_size))
            .with_n_batch(512);
        let mut ctx = model.new_context(llama_backend().map_err(anyhow::Error::msg)?, params)?;
        let mut batch = LlamaBatch::new(512, 1);
        let mut pos = 0;
        for slice in tokens.chunks(512) {
            batch.clear();
            for (i, &token) in slice.iter().enumerate() {
                batch.add(token, pos, &[0], i + 1 == slice.len())?;
                pos += 1;
            }
            ctx.decode(&mut batch)?;
        }

        let mut sampler = LlamaSampler::greedy();
        let mut generated = 0;
        let mut output = String::new();
        let mut pending = Vec::new();
        for _ in 0..count {
            let token = sampler.sample(&ctx, -1);
            if vocab.is_eog(token) {
                break;
            }
            generated += 1;
            pending.extend(vocab.token_to_piece(token, false, None));
            // Token boundaries need not be UTF-8 boundaries.
            if let Ok(piece) = std::str::from_utf8(&pending) {
                output.push_str(piece);
                if !piece.is_empty() && !emit(piece) {
                    break;
                }
                pending.clear();
            }
            if generated == count {
                break;
            }
            batch.clear();
            batch.add(token, pos, &[0], true)?;
            ctx.decode(&mut batch)?;
            pos += 1;
        }
        Ok(json!({"text":output,"tokens":generated}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_metal_requires_device() {
        if device().is_none() {
            assert!(Model::load(Path::new("missing.gguf"))
                .err()
                .unwrap()
                .to_string()
                .contains("No Metal device"));
        }
    }

    #[test]
    #[ignore = "Set NEXUS_TEST_GGUF to SmolLM2 135M Instruct Q8_0"]
    fn llama_generation() -> Result<()> {
        let path = PathBuf::from(std::env::var_os("NEXUS_TEST_GGUF").context("Missing fixture")?);
        #[cfg(target_os = "macos")]
        let m = Model::load(&path)?;
        #[cfg(not(target_os = "macos"))]
        let m = Model::open(&path, &LlamaModelParams::default().with_n_gpu_layers(0))?;
        let mut stream = String::new();
        let answer = m.infer(
            &json!({"prompt":"The capital of France is","max_tokens":8}),
            |chunk| {
                stream.push_str(chunk);
                true
            },
        )?;
        assert_eq!(answer["text"], stream);
        assert!(stream.contains("Paris"), "{stream}");
        let mut chunks = 0;
        m.infer(
            &json!({"messages":[{"role":"user","content":"Hello"}]}),
            |_| {
                chunks += 1;
                false
            },
        )?;
        assert_eq!(chunks, 1);
        assert!(m
            .infer(&json!({"prompt":"cat ".repeat(5000)}), |_| true)
            .is_err());
        Ok(())
    }
}
