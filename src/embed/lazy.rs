//! Lazy embedder: defer weight download/load until first real embed call.

use std::sync::OnceLock;

use anyhow::Result;

use super::Embedder;
use crate::config::EmbedParams;

/// Wraps a production embedder so weights load only on first non-empty embed.
///
/// `model_id()` is available immediately (from config) without touching the disk
/// or network. Empty `embed_documents` also skips initialization.
pub struct LazyEmbedder {
    model_id: String,
    params: EmbedParams,
    cell: OnceLock<Box<dyn Embedder>>,
}

impl LazyEmbedder {
    /// Construct without loading weights.
    pub fn new(params: EmbedParams) -> Self {
        Self {
            model_id: params.model_id.clone(),
            params,
            cell: OnceLock::new(),
        }
    }

    /// Test helper: lazy wrapper around a factory closure.
    #[cfg(test)]
    pub fn testing(
        model_id: impl Into<String>,
        factory: impl Fn() -> Result<Box<dyn Embedder>> + Send + Sync + 'static,
    ) -> TestingLazyEmbedder {
        TestingLazyEmbedder {
            model_id: model_id.into(),
            cell: OnceLock::new(),
            factory: Box::new(factory),
        }
    }

    /// Whether the underlying model has been initialized.
    pub fn is_loaded(&self) -> bool {
        self.cell.get().is_some()
    }

    /// Force-load weights (used by `setup` / `serve`).
    pub fn warm(&self) -> Result<&dyn Embedder> {
        self.inner()
    }

    fn inner(&self) -> Result<&dyn Embedder> {
        if self.cell.get().is_none() {
            let embedder = super::create_embedder(&self.params)?;
            let _ = self.cell.set(embedder);
        }
        Ok(self.cell.get().expect("embedder initialized").as_ref())
    }
}

impl Embedder for LazyEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.inner()?.embed_documents(texts)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.inner()?.embed_query(text)
    }
}

/// Test-only lazy embedder with an injectable factory.
#[cfg(test)]
pub struct TestingLazyEmbedder {
    model_id: String,
    cell: OnceLock<Box<dyn Embedder>>,
    factory: Box<dyn Fn() -> Result<Box<dyn Embedder>> + Send + Sync>,
}

#[cfg(test)]
impl TestingLazyEmbedder {
    pub fn is_loaded(&self) -> bool {
        self.cell.get().is_some()
    }

    fn inner(&self) -> Result<&dyn Embedder> {
        if self.cell.get().is_none() {
            let embedder = (self.factory)()?;
            let _ = self.cell.set(embedder);
        }
        Ok(self.cell.get().expect("embedder initialized").as_ref())
    }
}

#[cfg(test)]
impl Embedder for TestingLazyEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.inner()?.embed_documents(texts)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.inner()?.embed_query(text)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::embed::MockEmbedder;
    use crate::ops::{run_search, run_sync};
    use crate::protocol::{SearchRequest, SyncRequest, UpsertItem};
    use crate::store::VectorStore;

    fn counting_lazy(model_id: &str, loads: Arc<AtomicUsize>) -> TestingLazyEmbedder {
        let id = model_id.to_string();
        LazyEmbedder::testing(model_id.to_string(), move || {
            loads.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockEmbedder::new(id.clone(), 8)) as Box<dyn Embedder>)
        })
    }

    #[test]
    fn empty_documents_do_not_load() {
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        assert!(!lazy.is_loaded());
        assert!(lazy.embed_documents(&[]).unwrap().is_empty());
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert!(!lazy.is_loaded());
    }

    #[test]
    fn sync_unchanged_hashes_never_loads() {
        let store = VectorStore::open_in_memory().unwrap();
        let seed = MockEmbedder::new("mock", 8);
        let req = SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "1".into(),
                hash: "sha256:aaa".into(),
                text: "hello".into(),
            }],
            delete_ids: vec![],
        };
        assert_eq!(run_sync(&store, &seed, &req).unwrap().synced, 1);

        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let again = run_sync(&store, &lazy, &req).unwrap();
        assert_eq!(again.synced, 0);
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert!(!lazy.is_loaded());
    }

    #[test]
    fn sync_delete_only_never_loads() {
        let store = VectorStore::open_in_memory().unwrap();
        let seed = MockEmbedder::new("mock", 8);
        run_sync(
            &store,
            &seed,
            &SyncRequest {
                namespace: "/ns".into(),
                full: false,
                upsert: vec![UpsertItem {
                    id: "1".into(),
                    hash: "h".into(),
                    text: "x".into(),
                }],
                delete_ids: vec![],
            },
        )
        .unwrap();

        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let resp = run_sync(
            &store,
            &lazy,
            &SyncRequest {
                namespace: "/ns".into(),
                full: false,
                upsert: vec![],
                delete_ids: vec!["1".into()],
            },
        )
        .unwrap();
        assert_eq!(resp.deleted, 1);
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert!(!lazy.is_loaded());
    }

    #[test]
    fn search_empty_candidates_never_loads() {
        let store = VectorStore::open_in_memory().unwrap();
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let resp = run_search(
            &store,
            &lazy,
            &SearchRequest {
                namespace: "/ns".into(),
                query: "anything".into(),
                limit: Some(10),
                candidate_ids: Some(vec![]),
            },
        )
        .unwrap();
        assert!(resp.items.is_empty());
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert!(!lazy.is_loaded());
    }

    #[test]
    fn real_embed_loads_once() {
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let _ = lazy.embed_query("hi").unwrap();
        let _ = lazy.embed_documents(&["a", "b"]).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(lazy.is_loaded());
    }
}
