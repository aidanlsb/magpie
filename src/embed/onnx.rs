//! Optional ONNX Runtime embedder (Magpie feature `onnx`).

use std::sync::Mutex;

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};

use super::registry::PromptStyle;
use super::{embed_in_batches, l2_normalize, Embedder, EMBED_SUB_BATCH_SIZE};
use crate::config::EmbedParams;

/// ONNX `TextEmbedding` wrapper. Built only with `--features onnx`.
pub struct OnnxEmbedder {
    inner: Mutex<TextEmbedding>,
    model_id: String,
    prompt: PromptStyle,
}

impl OnnxEmbedder {
    pub fn load(model: EmbeddingModel, params: &EmbedParams) -> Result<Self> {
        std::fs::create_dir_all(&params.cache_dir)
            .with_context(|| format!("create model cache {}", params.cache_dir.display()))?;

        let model_id = params.model_id.clone();
        eprintln!(
            "magpie embed: backend=Onnx model={model_id} cache={}",
            params.cache_dir.display()
        );

        let options = TextInitOptions::new(model)
            .with_cache_dir(params.cache_dir.clone())
            .with_show_download_progress(true)
            .with_max_length(params.max_length);

        let text = TextEmbedding::try_new(options)
            .with_context(|| format!("initialize ONNX model {model_id}"))?;

        let prompt = infer_onnx_prompt(&model_id);
        Ok(Self {
            inner: Mutex::new(text),
            model_id,
            prompt,
        })
    }

    fn infer_chunk(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        let mut out = guard
            .embed(texts, None)
            .context("ONNX fastembed inference failed")?;
        for v in &mut out {
            l2_normalize(v);
        }
        Ok(out)
    }
}

impl Embedder for OnnxEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        embed_in_batches(texts, EMBED_SUB_BATCH_SIZE, |chunk| {
            let prefixed: Vec<String> = chunk
                .iter()
                .map(|t| self.prompt.prefix_document(t))
                .collect();
            self.infer_chunk(&prefixed)
        })
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let prefixed = self.prompt.prefix_query(text);
        let mut out = self.infer_chunk(&[prefixed])?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
    }

    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        // Verbatim: no PromptStyle prefixes (callers supply their own if needed).
        embed_in_batches(texts, EMBED_SUB_BATCH_SIZE, |chunk| {
            let owned: Vec<String> = chunk.iter().map(|t| (*t).to_string()).collect();
            self.infer_chunk(&owned)
        })
    }
}

fn infer_onnx_prompt(model_id: &str) -> PromptStyle {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("nomic") {
        PromptStyle::Nomic
    } else {
        PromptStyle::None
    }
}
