//! `fastembed`-backed production embedder.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};

use super::{l2_normalize, Embedder, PrefixStyle};

/// Local ONNX embedder via `fastembed`.
pub struct FastEmbedEmbedder {
    inner: Mutex<TextEmbedding>,
    model_id: String,
    prefixes: PrefixStyle,
}

impl FastEmbedEmbedder {
    /// Load (and download if needed) the given model into `cache_dir`.
    pub fn new(model: EmbeddingModel, cache_dir: &Path) -> Result<Self> {
        let model_id = format!("{:?}", model);
        let prefixes = PrefixStyle::for_model_id(&model_id);

        std::fs::create_dir_all(cache_dir)
            .with_context(|| format!("create model cache {}", cache_dir.display()))?;

        let options = TextInitOptions::new(model)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(true);

        let text = TextEmbedding::try_new(options)
            .with_context(|| format!("initialize fastembed model {model_id}"))?;

        Ok(Self {
            inner: Mutex::new(text),
            model_id,
            prefixes,
        })
    }

    fn embed_raw(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        let mut out = guard
            .embed(texts, None)
            .context("fastembed inference failed")?;
        for v in &mut out {
            l2_normalize(v);
        }
        Ok(out)
    }
}

impl Embedder for FastEmbedEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prefixed: Vec<String> = texts
            .iter()
            .map(|t| self.prefixes.prefix_document(t))
            .collect();
        self.embed_raw(&prefixed)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let prefixed = self.prefixes.prefix_query(text);
        let mut out = self.embed_raw(&[prefixed])?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
    }
}
