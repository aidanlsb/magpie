//! Candle-backed EmbeddingGemma 2 embedder via `fastembed`.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use fastembed::EmbeddingGemma2TextEmbedding;

use super::Embedder;
use crate::config::{storage_model_id, DevicePref, DEFAULT_DIM};

const PROMPT_DOCUMENT: &str = "Document";
const PROMPT_SEARCH_QUERY: &str = "SearchQuery";

/// Local Candle embedder (`EmbeddingGemma2TextEmbedding`).
pub struct FastEmbedEmbedder {
    inner: Mutex<EmbeddingGemma2TextEmbedding>,
    model_id: String,
}

impl FastEmbedEmbedder {
    /// Load (and download if needed) `model` (HF repo id) into `cache_dir`.
    pub fn new(
        model: &str,
        cache_dir: &Path,
        dim: usize,
        max_length: usize,
        device_pref: DevicePref,
    ) -> Result<Self> {
        std::fs::create_dir_all(cache_dir)
            .with_context(|| format!("create model cache {}", cache_dir.display()))?;

        // `EmbeddingGemma2TextEmbedding::from_hf` resolves weights via
        // `fastembed::get_cache_dir()`, which reads `FASTEMBED_CACHE_DIR`
        // (default `.fastembed_cache`). Point it at Magpie's cache.
        std::env::set_var("FASTEMBED_CACHE_DIR", cache_dir);

        let (device, dtype) = select_device(device_pref);
        eprintln!(
            "magpie embed: model={model} dim={dim} max_length={max_length} device={device:?} dtype={dtype:?} cache={}",
            cache_dir.display()
        );

        let mut text = EmbeddingGemma2TextEmbedding::from_hf(model, &device, dtype, max_length)
            .map_err(|e| anyhow::anyhow!("initialize EmbeddingGemma 2 ({model}): {e}"))?;

        if dim != DEFAULT_DIM {
            text = text
                .with_output_dim(dim)
                .map_err(|e| anyhow::anyhow!("set output dim {dim}: {e}"))?;
        }

        Ok(Self {
            inner: Mutex::new(text),
            model_id: storage_model_id(model, dim),
        })
    }

    fn embed_with_task(&self, texts: &[&str], prompt_name: &str) -> Result<Vec<Vec<f32>>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;

        match guard.embed_with_prompt(texts, Some(prompt_name)) {
            Ok(v) => Ok(v),
            Err(e) => {
                let msg = e.to_string();
                // Custom / incomplete repos may omit task prompts; fall back.
                if msg.contains("unknown prompt name") {
                    eprintln!(
                        "magpie: prompt '{prompt_name}' missing; embedding without task prompt"
                    );
                    guard
                        .embed(texts)
                        .map_err(|e2| anyhow::anyhow!("fastembed inference failed: {e2}"))
                } else {
                    Err(anyhow::anyhow!("fastembed inference failed: {e}"))
                }
            }
        }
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
        // Already L2-normalized by EmbeddingGemma2TextEmbedding.
        self.embed_with_task(texts, PROMPT_DOCUMENT)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let mut out = self.embed_with_task(&[text], PROMPT_SEARCH_QUERY)?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
    }
}

fn select_device(pref: DevicePref) -> (Device, DType) {
    if pref == DevicePref::Cpu {
        return (Device::Cpu, DType::F32);
    }

    #[cfg(target_os = "macos")]
    {
        match Device::new_metal(0) {
            Ok(dev) => {
                // EmbeddingGemma 2's fused Metal kernels require BF16.
                return (dev, DType::BF16);
            }
            Err(e) => {
                eprintln!("magpie: Metal init failed ({e}); falling back to CPU F32");
            }
        }
    }

    // Never F16 — EmbeddingGemma 2 overflows float16.
    (Device::Cpu, DType::F32)
}
