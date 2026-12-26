//! One thread owns the model and shares it between requests.
//!
//! The thread runs one model call at a time and moves to the next request after
//! each call, so a short query waits for a call or two and not for a whole bulk
//! request. It loads the model on first use and can unload it when idle.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::oneshot;
use tracing::info;

use crate::config::EmbedParams;
use crate::embed::{Embedder, LlamaEmbedder, PromptStyle};
use crate::ops::{EmbedError, ValidatedEmbeddings};

/// Most requests that take turns at once. As many again can wait to join them;
/// beyond that, requests fail with [`EmbedError::Overloaded`].
const MAX_ACTIVE: usize = 64;

type Reply = Result<Vec<Vec<f32>>, EmbedError>;

struct Job {
    /// Texts with prompts applied.
    texts: Vec<String>,
    dimensions: Option<usize>,
    vectors: Vec<Vec<f32>>,
    reply: oneshot::Sender<Reply>,
}

/// Handle to the model thread. Dropping it frees the model and ends the thread.
pub struct EmbedWorker {
    model_id: String,
    prompt: PromptStyle,
    loaded: Arc<AtomicBool>,
    /// `None` only while dropping.
    jobs: Option<SyncSender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl EmbedWorker {
    /// Worker for a production model. Nothing loads until the first request.
    ///
    /// The model unloads after `idle_unload` without requests; `None` keeps it.
    pub fn new(params: EmbedParams, idle_unload: Option<Duration>) -> Self {
        Self::with_loader(
            params.model_id.clone(),
            params.model.prompt,
            idle_unload,
            move || Ok(Box::new(LlamaEmbedder::load(&params)?)),
        )
    }

    /// Worker for any [`Embedder`]. `load` runs on the worker thread.
    pub fn with_loader(
        model_id: impl Into<String>,
        prompt: PromptStyle,
        idle_unload: Option<Duration>,
        load: impl Fn() -> Result<Box<dyn Embedder>> + Send + 'static,
    ) -> Self {
        let (sender, receiver) = sync_channel(MAX_ACTIVE);
        let loaded = Arc::new(AtomicBool::new(false));
        let thread = std::thread::Builder::new()
            .name("embed".into())
            .spawn({
                let loaded = Arc::clone(&loaded);
                move || run(&receiver, &loaded, idle_unload, load)
            })
            .expect("spawn embed thread");
        Self {
            model_id: model_id.into(),
            prompt,
            loaded,
            jobs: Some(sender),
            thread: Some(thread),
        }
    }

    /// Canonical model id (e.g. `Qwen/Qwen3-Embedding-0.6B:256`).
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Whether the weights are in memory. Never waits for the model.
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    /// Load the model now if it is not loaded.
    pub async fn warm(&self) -> Result<(), EmbedError> {
        let reply = self.submit(Vec::new(), None)?;
        reply.await.map_err(|_| stopped())??;
        Ok(())
    }

    /// Embed a request's texts in order. Dropping the future cancels the rest.
    pub async fn embed(&self, request: &ValidatedEmbeddings) -> Reply {
        self.submit_request(request)?.await.map_err(|_| stopped())?
    }

    /// [`Self::embed`] for callers outside an async runtime.
    pub fn embed_blocking(&self, request: &ValidatedEmbeddings) -> Reply {
        self.submit_request(request)?
            .blocking_recv()
            .map_err(|_| stopped())?
    }

    fn submit_request(
        &self,
        request: &ValidatedEmbeddings,
    ) -> Result<oneshot::Receiver<Reply>, EmbedError> {
        let texts = request
            .texts
            .iter()
            .map(|text| self.prompt.apply(request.input_type, text))
            .collect();
        self.submit(texts, request.dimensions)
    }

    fn submit(
        &self,
        texts: Vec<String>,
        dimensions: Option<usize>,
    ) -> Result<oneshot::Receiver<Reply>, EmbedError> {
        let (reply, receiver) = oneshot::channel();
        let job = Job {
            vectors: Vec::with_capacity(texts.len()),
            texts,
            dimensions,
            reply,
        };
        let jobs = self.jobs.as_ref().expect("only taken on drop");
        match jobs.try_send(job) {
            Ok(()) => Ok(receiver),
            Err(TrySendError::Full(_)) => Err(EmbedError::Overloaded),
            Err(TrySendError::Disconnected(_)) => Err(stopped()),
        }
    }
}

impl Drop for EmbedWorker {
    fn drop(&mut self) {
        // Closing the channel ends the thread. Wait for it, so that the model is
        // freed before the process tears down the GPU driver.
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn stopped() -> EmbedError {
    EmbedError::Internal(anyhow::anyhow!("embedding thread stopped"))
}

fn run(
    jobs: &Receiver<Job>,
    loaded: &AtomicBool,
    idle_unload: Option<Duration>,
    load: impl Fn() -> Result<Box<dyn Embedder>>,
) {
    let mut model: Option<Box<dyn Embedder>> = None;
    let mut active: VecDeque<Job> = VecDeque::new();
    loop {
        let Some(mut job) = active.pop_front() else {
            let next = match idle_unload.filter(|_| model.is_some()) {
                Some(timeout) => jobs.recv_timeout(timeout),
                None => jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match next {
                Ok(job) => active.push_back(job),
                Err(RecvTimeoutError::Timeout) => {
                    model = None;
                    loaded.store(false, Ordering::Relaxed);
                    info!("unloaded idle embedding model");
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
            continue;
        };

        // The caller has gone, for example because an HTTP client disconnected.
        if job.reply.is_closed() {
            continue;
        }

        let result = take_turn(&mut job, &mut model, &load);
        loaded.store(model.is_some(), Ordering::Relaxed);

        // Requests that arrived during the call go ahead of this one.
        let room = MAX_ACTIVE.saturating_sub(active.len() + 1);
        active.extend(jobs.try_iter().take(room));
        match result {
            Ok(()) if job.vectors.len() < job.texts.len() => active.push_back(job),
            Ok(()) => drop(job.reply.send(Ok(job.vectors))),
            Err(err) => drop(job.reply.send(Err(err))),
        }
    }
}

/// Run one model call for `job`, loading the model first if needed.
fn take_turn(
    job: &mut Job,
    model: &mut Option<Box<dyn Embedder>>,
    load: impl Fn() -> Result<Box<dyn Embedder>>,
) -> Result<(), EmbedError> {
    let model = match model {
        Some(model) => model,
        None => model.insert(load()?),
    };
    if let Some(requested) = job.dimensions {
        let served = model.dimensions();
        if requested != served {
            return Err(EmbedError::BadRequest(format!(
                "dimensions {requested} does not match the served size {served}; \
                 choose the size with --dim / MAGPIE_DIM"
            )));
        }
    }
    let rest = &job.texts[job.vectors.len()..];
    if !rest.is_empty() {
        let vectors = model.embed_next(rest)?;
        if vectors.is_empty() || vectors.len() > rest.len() {
            return Err(EmbedError::Internal(anyhow::anyhow!(
                "embedder returned {} vectors for {} texts",
                vectors.len(),
                rest.len()
            )));
        }
        job.vectors.extend(vectors);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::{channel, Sender};
    use std::time::Instant;

    use super::*;
    use crate::embed::MockEmbedder;
    use crate::protocol::{EmbeddingInputType, EncodingFormat};

    /// Embeds one text per call. Reports each text, then waits for permission.
    struct SteppedEmbedder {
        started: Sender<String>,
        permits: Receiver<()>,
    }

    impl Embedder for SteppedEmbedder {
        fn dimensions(&self) -> usize {
            1
        }

        fn embed_next(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.started.send(texts[0].clone())?;
            self.permits.recv()?;
            Ok(vec![vec![1.0]])
        }
    }

    fn stepped() -> (EmbedWorker, Receiver<String>, Sender<()>) {
        let (started, starts) = channel();
        let (permit, permits) = channel();
        let model = std::sync::Mutex::new(Some(SteppedEmbedder { started, permits }));
        let worker = EmbedWorker::with_loader("mock", PromptStyle::None, None, move || {
            Ok(Box::new(model.lock().unwrap().take().unwrap()))
        });
        (worker, starts, permit)
    }

    fn submit(worker: &EmbedWorker, texts: &[&str]) -> oneshot::Receiver<Reply> {
        worker.submit_request(&request(texts)).unwrap()
    }

    fn request(texts: &[&str]) -> ValidatedEmbeddings {
        ValidatedEmbeddings {
            texts: texts.iter().map(|t| t.to_string()).collect(),
            input_type: EmbeddingInputType::Raw,
            encoding_format: EncodingFormat::Float,
            dimensions: None,
        }
    }

    fn counting(idle: Option<Duration>) -> (EmbedWorker, Arc<AtomicUsize>) {
        let loads = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&loads);
        let worker = EmbedWorker::with_loader("mock", PromptStyle::None, idle, move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockEmbedder::new(8)))
        });
        (worker, loads)
    }

    #[test]
    fn a_query_runs_after_the_current_call_of_a_bulk_request() {
        let (worker, starts, permit) = stepped();
        let bulk = submit(&worker, &["b0", "b1", "b2"]);
        assert_eq!(starts.recv().unwrap(), "b0");
        let query = submit(&worker, &["q"]);
        for expected in ["q", "b1", "b2"] {
            permit.send(()).unwrap();
            assert_eq!(starts.recv().unwrap(), expected);
        }
        permit.send(()).unwrap();
        assert_eq!(query.blocking_recv().unwrap().unwrap().len(), 1);
        assert_eq!(bulk.blocking_recv().unwrap().unwrap().len(), 3);
    }

    #[test]
    fn an_abandoned_request_stops() {
        let (worker, starts, permit) = stepped();
        let bulk = submit(&worker, &["b0", "b1", "b2"]);
        assert_eq!(starts.recv().unwrap(), "b0");
        let query = submit(&worker, &["q"]);
        drop(bulk);
        permit.send(()).unwrap();
        permit.send(()).unwrap();
        query.blocking_recv().unwrap().unwrap();
        drop(worker);
        assert_eq!(starts.iter().collect::<Vec<_>>(), ["q"]);
    }

    #[test]
    fn a_full_queue_is_overloaded() {
        let (worker, starts, permit) = stepped();
        let _current = submit(&worker, &["b0"]);
        starts.recv().unwrap();
        let _waiting: Vec<_> = (0..MAX_ACTIVE).map(|_| submit(&worker, &["w"])).collect();
        let err = worker.submit_request(&request(&["x"])).unwrap_err();
        assert!(matches!(err, EmbedError::Overloaded));
        drop(permit);
    }

    #[test]
    fn is_loaded_does_not_wait_for_a_load() {
        let (finish, finished) = channel::<()>();
        let (start, started) = channel();
        let worker = EmbedWorker::with_loader("mock", PromptStyle::None, None, move || {
            start.send(())?;
            finished.recv()?;
            Ok(Box::new(MockEmbedder::new(8)))
        });
        assert!(!worker.is_loaded());
        let reply = submit(&worker, &["a"]);
        started.recv().unwrap();
        assert!(!worker.is_loaded());
        finish.send(()).unwrap();
        reply.blocking_recv().unwrap().unwrap();
        assert!(worker.is_loaded());
    }

    #[test]
    fn loads_once_and_keeps_the_model_without_idle_unload() {
        let (worker, loads) = counting(None);
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        worker.embed_blocking(&request(&["a"])).unwrap();
        worker.embed_blocking(&request(&["b"])).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(worker.is_loaded());
    }

    #[test]
    fn unloads_when_idle_and_reloads() {
        let (worker, loads) = counting(Some(Duration::from_millis(20)));
        worker.embed_blocking(&request(&["a"])).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while worker.is_loaded() {
            assert!(Instant::now() < deadline, "model never unloaded");
            std::thread::sleep(Duration::from_millis(5));
        }
        worker.embed_blocking(&request(&["b"])).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_failed_load_is_retried_by_the_next_request() {
        let attempts = AtomicUsize::new(0);
        let worker = EmbedWorker::with_loader("mock", PromptStyle::None, None, move || {
            if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                anyhow::bail!("no network");
            }
            Ok(Box::new(MockEmbedder::new(8)))
        });
        let err = worker.embed_blocking(&request(&["a"])).unwrap_err();
        assert!(err.to_string().contains("no network"));
        assert!(!worker.is_loaded());
        assert!(worker.embed_blocking(&request(&["a"])).is_ok());
    }

    #[test]
    fn dimensions_must_match_the_served_size() {
        let (worker, _) = counting(None);
        let mut req = request(&["a"]);
        req.dimensions = Some(8);
        assert!(worker.embed_blocking(&req).is_ok());
        req.dimensions = Some(4);
        let err = worker.embed_blocking(&req).unwrap_err();
        assert!(matches!(&err, EmbedError::BadRequest(m) if m.contains("served size 8")));
    }
}
