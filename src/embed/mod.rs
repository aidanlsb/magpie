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

use anyhow::Result;

use crate::config::EmbedParams;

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
}
