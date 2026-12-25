//! Embedding backends behind a testable [`Embedder`] trait.

mod candle;
mod device;
mod lazy;
#[cfg(feature = "onnx")]
mod onnx;
mod registry;

pub use candle::{validate_params, CandleEmbedder};
pub use lazy::LazyEmbedder;
pub use registry::{
    known_aliases, resolve_model, BackendKind, DimSupport, ModelSpec, PromptStyle, ResolvedModel,
};

use std::time::Duration;

use anyhow::Result;

use crate::config::EmbedParams;

/// Max texts per underlying inference call (keeps peak memory bounded on bulk
/// `/v1/embeddings` and large sync batches).
pub const EMBED_SUB_BATCH_SIZE: usize = 32;

/// Pluggable embedding backend.
///
/// Implementations must return **unit-normalized** `f32` vectors so cosine
/// similarity reduces to a dot product in the store layer.
pub trait Embedder: Send + Sync {
    /// Stable model identifier stored alongside each vector
    /// (e.g. `google/embeddinggemma-2` or `google/embeddinggemma-2:256`).
    fn model_id(&self) -> &str;

    /// Embed document / passage texts (apply model-appropriate prefixes).
    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Embed a single search query.
    fn embed_query(&self, text: &str) -> Result<Vec<f32>>;

    /// Embed texts **verbatim** with no query/document prompt insertion.
    ///
    /// Used by OpenAI-compatible `POST /v1/embeddings`. Callers that need task
    /// prompts (e.g. EmbeddingGemma 2) must supply them in the input strings.
    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Whether model weights are currently resident (for `/health`).
    ///
    /// Default: always loaded. Lazy / idle-unload wrappers override this.
    fn is_loaded(&self) -> bool {
        true
    }

    /// If idle long enough with no in-flight embeds, drop weights. Returns true
    /// when an unload happened. Default: no-op.
    fn try_unload_idle(&self, _timeout: Duration) -> bool {
        false
    }
}

/// Run `embed_chunk` over `texts` in bounded sub-batches, preserving order.
pub fn embed_in_batches(
    texts: &[&str],
    batch_size: usize,
    mut embed_chunk: impl FnMut(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let batch_size = batch_size.max(1);
    let mut out = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(batch_size) {
        let part = embed_chunk(chunk)?;
        if part.len() != chunk.len() {
            anyhow::bail!(
                "embedder returned {} vectors for {} texts",
                part.len(),
                chunk.len()
            );
        }
        out.extend(part);
    }
    Ok(out)
}

/// Eagerly construct the production embedder for `params` (downloads on first use).
pub fn create_embedder(params: &EmbedParams) -> Result<Box<dyn Embedder>> {
    match &params.model.backend {
        BackendKind::EmbeddingGemma2
        | BackendKind::NomicV2Moe
        | BackendKind::BertText
        | BackendKind::Qwen3 => Ok(Box::new(CandleEmbedder::load(params)?)),
        #[cfg(feature = "onnx")]
        BackendKind::Onnx(model) => Ok(Box::new(onnx::OnnxEmbedder::load(model.clone(), params)?)),
    }
}

/// Construct a lazy production embedder (no download until embed).
pub fn lazy_embedder(params: EmbedParams) -> LazyEmbedder {
    LazyEmbedder::new(params)
}

/// L2-normalize a vector in place. No-op for zero vectors.
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in v {
            *x /= norm;
        }
    }
}

/// Deterministic mock embedder for tests (no model download).
#[derive(Debug, Clone)]
pub struct MockEmbedder {
    model_id: String,
    dims: usize,
}

impl MockEmbedder {
    pub fn new(model_id: impl Into<String>, dims: usize) -> Self {
        Self {
            model_id: model_id.into(),
            dims: dims.max(1),
        }
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; self.dims];
        for (i, b) in text.bytes().enumerate() {
            let idx = (i + b as usize) % self.dims;
            v[idx] += (b as f32) * 0.01 + 0.1;
        }
        v[0] += text.len() as f32 * 0.001;
        l2_normalize(&mut v);
        v
    }
}

impl Embedder for MockEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_one(text))
    }

    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_unit_length() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn mock_is_deterministic() {
        let m = MockEmbedder::new("mock", 8);
        let a = m.embed_query("hello").unwrap();
        let b = m.embed_query("hello").unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn embed_in_batches_preserves_order_and_chunking() {
        let owned: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let mut sizes = Vec::new();
        let out = embed_in_batches(&refs, 3, |chunk| {
            sizes.push(chunk.len());
            Ok(chunk.iter().map(|t| vec![t.len() as f32]).collect())
        })
        .unwrap();
        assert_eq!(sizes, vec![3, 3, 3, 1]);
        assert_eq!(out.len(), 10);
        assert_eq!(out[9][0], 2.0); // "t9".len()
    }
}
