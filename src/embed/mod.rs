//! Embedding backends behind a testable [`Embedder`] trait.

mod llama;
mod registry;

pub use llama::LlamaEmbedder;
pub use registry::{
    known_aliases, resolve_model, DimSupport, ModelSpec, PromptStyle, ResolvedModel,
};

use anyhow::Result;

/// A loaded model.
///
/// Implementations must return **unit-normalized** `f32` vectors.
pub trait Embedder {
    /// Length of the vectors this embedder returns.
    fn dimensions(&self) -> usize;

    /// Embed the first one or more of `texts` in a single model call, as many as
    /// fit, and return their vectors in order. `texts` is not empty.
    ///
    /// Texts are embedded verbatim; the caller has applied any prompt.
    fn embed_next(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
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
    dims: usize,
}

impl MockEmbedder {
    /// Most texts per call.
    pub const CALL_TEXTS: usize = 4;

    pub fn new(dims: usize) -> Self {
        Self { dims: dims.max(1) }
    }

    pub fn embed_one(&self, text: &str) -> Vec<f32> {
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
    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed_next(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .take(Self::CALL_TEXTS)
            .map(|t| self.embed_one(t))
            .collect())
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
}
