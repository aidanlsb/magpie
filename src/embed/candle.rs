//! Pure-Rust Candle embedders via `fastembed`.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use fastembed::{
    BertTextEmbedding, EmbeddingGemma2TextEmbedding, NomicV2MoeTextEmbedding, Qwen3TextEmbedding,
};

use super::device::select_device;
use super::registry::{BackendKind, PromptStyle, ResolvedModel};
use super::{embed_in_batches, Embedder, EMBED_SUB_BATCH_SIZE};
use crate::config::EmbedParams;

const PROMPT_DOCUMENT: &str = "Document";
const PROMPT_SEARCH_QUERY: &str = "SearchQuery";

enum CandleInner {
    Gemma2(EmbeddingGemma2TextEmbedding),
    Nomic(NomicV2MoeTextEmbedding),
    Bert(BertTextEmbedding),
    Qwen3(Qwen3TextEmbedding),
}

/// Production Candle embedder for one resolved model.
pub struct CandleEmbedder {
    inner: Mutex<CandleInner>,
    model_id: String,
    prompt: PromptStyle,
}

impl CandleEmbedder {
    pub fn load(params: &EmbedParams) -> Result<Self> {
        prepare_cache(&params.cache_dir)?;
        let (device, dtype) = select_device(params.device, &params.model.backend);
        eprintln!(
            "magpie embed: backend={:?} model={} dim={:?} max_length={} device={device:?} dtype={dtype:?} cache={}",
            params.model.backend,
            params.model.repo_id,
            params.dim,
            params.max_length,
            params.cache_dir.display()
        );

        let inner = match &params.model.backend {
            BackendKind::EmbeddingGemma2 => {
                CandleInner::Gemma2(load_gemma2(params, &device, dtype)?)
            }
            BackendKind::NomicV2Moe => CandleInner::Nomic(load_nomic(params, &device, dtype)?),
            BackendKind::BertText => CandleInner::Bert(load_bert(params, &device, dtype)?),
            BackendKind::Qwen3 => CandleInner::Qwen3(load_qwen3(params, &device, dtype)?),
            #[cfg(feature = "onnx")]
            BackendKind::Onnx(_) => {
                anyhow::bail!("internal error: ONNX backend routed to Candle loader")
            }
        };

        Ok(Self {
            inner: Mutex::new(inner),
            model_id: params.model_id.clone(),
            prompt: params.model.prompt,
        })
    }

    fn with_inner<R>(&self, f: impl FnOnce(&CandleInner) -> Result<R>) -> Result<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        f(&guard)
    }

    /// One sub-batch of document-prompted embeddings (no further chunking).
    fn embed_documents_chunk(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.with_inner(|inner| match inner {
            CandleInner::Gemma2(m) => gemma2_embed(m, texts, Some(PROMPT_DOCUMENT)),
            CandleInner::Nomic(m) => {
                let prefixed: Vec<String> = texts
                    .iter()
                    .map(|t| self.prompt.prefix_document(t))
                    .collect();
                m.embed(&prefixed)
                    .map_err(|e| anyhow::anyhow!("nomic embed failed: {e}"))
            }
            CandleInner::Bert(m) => m
                .embed(texts)
                .map_err(|e| anyhow::anyhow!("bert embed failed: {e}")),
            CandleInner::Qwen3(m) => {
                let prefixed: Vec<String> = texts
                    .iter()
                    .map(|t| self.prompt.prefix_document(t))
                    .collect();
                m.embed(&prefixed)
                    .map_err(|e| anyhow::anyhow!("qwen3 embed failed: {e}"))
            }
        })
    }

    /// One sub-batch of verbatim embeddings (no task prompts / string prefixes).
    fn embed_raw_chunk(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.with_inner(|inner| match inner {
            // None prompt name → fastembed skips EmbeddingGemma task prompts.
            CandleInner::Gemma2(m) => gemma2_embed(m, texts, None),
            CandleInner::Nomic(m) => m
                .embed(texts)
                .map_err(|e| anyhow::anyhow!("nomic embed failed: {e}")),
            CandleInner::Bert(m) => m
                .embed(texts)
                .map_err(|e| anyhow::anyhow!("bert embed failed: {e}")),
            CandleInner::Qwen3(m) => m
                .embed(texts)
                .map_err(|e| anyhow::anyhow!("qwen3 embed failed: {e}")),
        })
    }
}

impl Embedder for CandleEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        embed_in_batches(texts, EMBED_SUB_BATCH_SIZE, |chunk| {
            self.embed_documents_chunk(chunk)
        })
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.with_inner(|inner| match inner {
            CandleInner::Gemma2(m) => {
                let mut out = gemma2_embed(m, &[text], Some(PROMPT_SEARCH_QUERY))?;
                out.pop()
                    .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
            }
            CandleInner::Nomic(m) => {
                let prefixed = self.prompt.prefix_query(text);
                let mut out = m
                    .embed(&[prefixed])
                    .map_err(|e| anyhow::anyhow!("nomic embed failed: {e}"))?;
                out.pop()
                    .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
            }
            CandleInner::Bert(m) => {
                let mut out = m
                    .embed(&[text])
                    .map_err(|e| anyhow::anyhow!("bert embed failed: {e}"))?;
                out.pop()
                    .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
            }
            CandleInner::Qwen3(m) => {
                let prefixed = self.prompt.prefix_query(text);
                let mut out = m
                    .embed(&[prefixed])
                    .map_err(|e| anyhow::anyhow!("qwen3 embed failed: {e}"))?;
                out.pop()
                    .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
            }
        })
    }

    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        embed_in_batches(texts, EMBED_SUB_BATCH_SIZE, |chunk| {
            self.embed_raw_chunk(chunk)
        })
    }
}

fn prepare_cache(cache_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(cache_dir)
        .with_context(|| format!("create model cache {}", cache_dir.display()))?;
    // Candle `from_hf` loaders read `fastembed::get_cache_dir()` → `FASTEMBED_CACHE_DIR`.
    std::env::set_var("FASTEMBED_CACHE_DIR", cache_dir);
    Ok(())
}

fn load_gemma2(
    params: &EmbedParams,
    device: &Device,
    dtype: DType,
) -> Result<EmbeddingGemma2TextEmbedding> {
    let mut text = EmbeddingGemma2TextEmbedding::from_hf(
        &params.model.repo_id,
        device,
        dtype,
        params.max_length,
    )
    .map_err(|e| {
        anyhow::anyhow!(
            "initialize EmbeddingGemma 2 ({}): {e}",
            params.model.repo_id
        )
    })?;

    if let Some(dim) = params.dim {
        text = text
            .with_output_dim(dim)
            .map_err(|e| anyhow::anyhow!("set output dim {dim}: {e}"))?;
    }
    Ok(text)
}

fn load_nomic(
    params: &EmbedParams,
    device: &Device,
    dtype: DType,
) -> Result<NomicV2MoeTextEmbedding> {
    NomicV2MoeTextEmbedding::from_hf(&params.model.repo_id, device, dtype, params.max_length)
        .map_err(|e| anyhow::anyhow!("initialize Nomic v2 MoE ({}): {e}", params.model.repo_id))
}

fn load_bert(params: &EmbedParams, device: &Device, dtype: DType) -> Result<BertTextEmbedding> {
    BertTextEmbedding::from_hf(&params.model.repo_id, device, dtype, params.max_length)
        .map_err(|e| anyhow::anyhow!("initialize BERT ({}): {e}", params.model.repo_id))
}

fn load_qwen3(params: &EmbedParams, device: &Device, dtype: DType) -> Result<Qwen3TextEmbedding> {
    let mut text =
        Qwen3TextEmbedding::from_hf(&params.model.repo_id, device, dtype, params.max_length)
            .map_err(|e| anyhow::anyhow!("initialize Qwen3 ({}): {e}", params.model.repo_id))?;
    if let Some(dim) = params.dim {
        text = text
            .with_output_dim(dim)
            .map_err(|e| anyhow::anyhow!("set output dim {dim}: {e}"))?;
    }
    Ok(text)
}

fn gemma2_embed(
    model: &EmbeddingGemma2TextEmbedding,
    texts: &[&str],
    prompt_name: Option<&str>,
) -> Result<Vec<Vec<f32>>> {
    match model.embed_with_prompt(texts, prompt_name) {
        Ok(v) => Ok(v),
        Err(e) => {
            let msg = e.to_string();
            if prompt_name.is_some() && msg.contains("unknown prompt name") {
                eprintln!(
                    "magpie: prompt '{}' missing; embedding without task prompt",
                    prompt_name.unwrap_or("")
                );
                model
                    .embed(texts)
                    .map_err(|e2| anyhow::anyhow!("fastembed inference failed: {e2}"))
            } else {
                Err(anyhow::anyhow!("fastembed inference failed: {e}"))
            }
        }
    }
}

/// Validate that `params` are compatible with a Candle/ONNX resolved model.
pub fn validate_params(model: &ResolvedModel, dim: Option<usize>, max_length: usize) -> Result<()> {
    if !(1..=model.max_length_limit).contains(&max_length) {
        anyhow::bail!(
            "max-length must be in 1..={} for {}, got {max_length}",
            model.max_length_limit,
            model.repo_id
        );
    }
    if let Some(d) = dim {
        match model.dim {
            Some(support) => {
                if !(support.min..=support.max).contains(&d) {
                    anyhow::bail!(
                        "dim must be in {}..={} for {}, got {d}",
                        support.min,
                        support.max,
                        model.repo_id
                    );
                }
            }
            None => anyhow::bail!(
                "model {} does not support --dim / MAGPIE_DIM (Matryoshka)",
                model.repo_id
            ),
        }
    }
    Ok(())
}
