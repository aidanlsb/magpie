//! Lazy embedder: defer weight download/load until first real embed call,
//! and optionally unload after an idle period (`magpie serve --idle-unload`).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

use super::Embedder;
use crate::config::EmbedParams;

struct Inner {
    embedder: Option<Arc<dyn Embedder>>,
    /// In-flight inference calls holding a clone of the Arc.
    active: usize,
    /// When `active` last dropped to zero (or when loaded with zero users).
    last_idle: Instant,
}

/// Wraps a production embedder so weights load only on first non-empty embed.
///
/// `model_id()` is available immediately (from config) without touching the disk
/// or network. Empty `embed_documents` / `embed_raw` also skip initialization.
///
/// Concurrent embeds share an `Arc`; [`Self::try_unload_idle`] only drops weights
/// when `active == 0` and the idle timeout has elapsed.
pub struct LazyEmbedder {
    model_id: String,
    params: EmbedParams,
    inner: Mutex<Inner>,
}

impl LazyEmbedder {
    /// Construct without loading weights.
    pub fn new(params: EmbedParams) -> Self {
        Self {
            model_id: params.model_id.clone(),
            params,
            inner: Mutex::new(Inner {
                embedder: None,
                active: 0,
                last_idle: Instant::now(),
            }),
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
            inner: Mutex::new(Inner {
                embedder: None,
                active: 0,
                last_idle: Instant::now(),
            }),
            factory: Box::new(factory),
        }
    }

    /// Whether the underlying model has been initialized.
    pub fn is_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.embedder.is_some())
            .unwrap_or(false)
    }

    /// Force-load weights (used by `setup` / eager `serve`).
    pub fn warm(&self) -> Result<()> {
        let _guard = self.acquire()?;
        Ok(())
    }

    /// In-flight request count (test / diagnostics).
    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.inner.lock().map(|g| g.active).unwrap_or(0)
    }

    fn acquire(&self) -> Result<Acquisition<'_>> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        if g.embedder.is_none() {
            let embedder = super::create_embedder(&self.params)?;
            g.embedder = Some(Arc::from(embedder));
        }
        let embedder = g.embedder.as_ref().expect("embedder just ensured").clone();
        g.active += 1;
        Ok(Acquisition {
            embedder,
            inner: &self.inner,
        })
    }
}

/// Holds an Arc clone and decrements `active` on drop.
struct Acquisition<'a> {
    embedder: Arc<dyn Embedder>,
    inner: &'a Mutex<Inner>,
}

impl Acquisition<'_> {
    fn get(&self) -> &dyn Embedder {
        self.embedder.as_ref()
    }
}

impl Drop for Acquisition<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            g.active = g.active.saturating_sub(1);
            if g.active == 0 {
                g.last_idle = Instant::now();
            }
        }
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
        let acq = self.acquire()?;
        acq.get().embed_documents(texts)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let acq = self.acquire()?;
        acq.get().embed_query(text)
    }

    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let acq = self.acquire()?;
        acq.get().embed_raw(texts)
    }

    fn is_loaded(&self) -> bool {
        LazyEmbedder::is_loaded(self)
    }

    fn try_unload_idle(&self, timeout: Duration) -> bool {
        if timeout.is_zero() {
            return false;
        }
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        if g.active > 0 || g.embedder.is_none() {
            return false;
        }
        if g.last_idle.elapsed() < timeout {
            return false;
        }
        g.embedder = None;
        true
    }
}

/// Test-only lazy embedder with an injectable factory.
#[cfg(test)]
pub struct TestingLazyEmbedder {
    model_id: String,
    inner: Mutex<Inner>,
    factory: Box<dyn Fn() -> Result<Box<dyn Embedder>> + Send + Sync>,
}

#[cfg(test)]
impl TestingLazyEmbedder {
    pub fn is_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.embedder.is_some())
            .unwrap_or(false)
    }

    pub fn active_count(&self) -> usize {
        self.inner.lock().map(|g| g.active).unwrap_or(0)
    }

    /// Force `last_idle` into the past so [`Embedder::try_unload_idle`] can fire.
    pub fn force_last_idle_ago(&self, ago: Duration) {
        if let Ok(mut g) = self.inner.lock() {
            g.last_idle = Instant::now().checked_sub(ago).unwrap_or_else(Instant::now);
        }
    }

    fn acquire(&self) -> Result<Acquisition<'_>> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        if g.embedder.is_none() {
            let embedder = (self.factory)()?;
            g.embedder = Some(Arc::from(embedder));
        }
        let embedder = g.embedder.as_ref().expect("embedder just ensured").clone();
        g.active += 1;
        Ok(Acquisition {
            embedder,
            inner: &self.inner,
        })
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
        let acq = self.acquire()?;
        acq.get().embed_documents(texts)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let acq = self.acquire()?;
        acq.get().embed_query(text)
    }

    fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let acq = self.acquire()?;
        acq.get().embed_raw(texts)
    }

    fn is_loaded(&self) -> bool {
        TestingLazyEmbedder::is_loaded(self)
    }

    fn try_unload_idle(&self, timeout: Duration) -> bool {
        if timeout.is_zero() {
            return false;
        }
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        if g.active > 0 || g.embedder.is_none() {
            return false;
        }
        if g.last_idle.elapsed() < timeout {
            return false;
        }
        g.embedder = None;
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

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
        assert!(lazy.embed_raw(&[]).unwrap().is_empty());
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
        let _ = lazy.embed_raw(&["c"]).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(lazy.is_loaded());
    }

    #[test]
    fn idle_unload_and_reload() {
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let _ = lazy.embed_raw(&["one"]).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(lazy.is_loaded());
        assert_eq!(lazy.active_count(), 0);

        // Not idle long enough yet.
        assert!(!lazy.try_unload_idle(Duration::from_secs(60)));
        assert!(lazy.is_loaded());

        lazy.force_last_idle_ago(Duration::from_secs(120));
        assert!(lazy.try_unload_idle(Duration::from_secs(60)));
        assert!(!lazy.is_loaded());

        let _ = lazy.embed_query("again").unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(lazy.is_loaded());
    }

    #[test]
    fn unload_skipped_while_active() {
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let _ = lazy.embed_raw(&["x"]).unwrap();
        lazy.force_last_idle_ago(Duration::from_secs(999));

        // Simulate an in-flight request: active > 0 blocks unload.
        {
            let mut g = lazy.inner.lock().unwrap();
            g.active = 1;
        }
        assert!(!Embedder::try_unload_idle(&lazy, Duration::from_secs(1)));
        assert!(lazy.is_loaded());
        {
            let mut g = lazy.inner.lock().unwrap();
            g.active = 0;
            g.last_idle = Instant::now()
                .checked_sub(Duration::from_secs(999))
                .unwrap();
        }
        assert!(Embedder::try_unload_idle(&lazy, Duration::from_secs(1)));
        assert!(!lazy.is_loaded());
    }

    #[test]
    fn zero_timeout_never_unloads() {
        let loads = Arc::new(AtomicUsize::new(0));
        let lazy = counting_lazy("mock", Arc::clone(&loads));
        let _ = lazy.embed_raw(&["x"]).unwrap();
        lazy.force_last_idle_ago(Duration::from_secs(999));
        assert!(!lazy.try_unload_idle(Duration::ZERO));
        assert!(lazy.is_loaded());
    }
}
