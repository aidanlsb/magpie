//! Local HTTP server (`magpie serve`).

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tracing::info;

use crate::embed::Embedder;
use crate::ops::{
    run_embeddings, run_search, run_sync, validate_embeddings_request, EmbeddingsValidationError,
};
use crate::protocol::{
    EmbeddingsRequest, EmbeddingsResponse, HealthResponse, SearchRequest, SearchResponse,
    SyncRequest, SyncResponse,
};
use crate::store::VectorStore;

/// Shared application state for the HTTP server.
pub struct AppState {
    pub embedder: Arc<dyn Embedder>,
    pub store: Mutex<VectorStore>,
    /// Canonical served model id (including `:dim` when truncated).
    pub model: String,
}

/// Build the Magpie HTTP router.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/sync", post(sync_handler))
        .route("/search", post(search_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .with_state(state)
}

/// Serve until SIGINT/SIGTERM.
///
/// When `idle_unload` is `Some(timeout)` with a non-zero duration, a background
/// task periodically calls [`Embedder::try_unload_idle`].
pub async fn serve(
    addr: SocketAddr,
    state: Arc<AppState>,
    idle_unload: Option<Duration>,
) -> Result<()> {
    if let Some(timeout) = idle_unload.filter(|d| !d.is_zero()) {
        let embedder = Arc::clone(&state.embedder);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                if embedder.try_unload_idle(timeout) {
                    info!("unloaded idle embedding model after {}s", timeout.as_secs());
                }
            }
        });
    }

    let app = router(state);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    info!("magpie listening on http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("http server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received");
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    // Never trigger a model load; `ready` reflects current residency.
    let ready = state.embedder.is_loaded();
    Json(HealthResponse {
        status: "ok".into(),
        model: state.model.clone(),
        ready,
    })
}

async fn sync_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SyncRequest>,
) -> Result<Json<SyncResponse>, ApiError> {
    let resp = tokio::task::spawn_blocking(move || {
        let store = state
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("store mutex poisoned"))?;
        run_sync(&store, state.embedder.as_ref(), &req)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow::anyhow!("sync task join error: {e}")))?
    .map_err(ApiError::from_embed_or_internal)?;

    Ok(Json(resp))
}

async fn search_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    let resp = tokio::task::spawn_blocking(move || {
        let store = state
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("store mutex poisoned"))?;
        run_search(&store, state.embedder.as_ref(), &req)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow::anyhow!("search task join error: {e}")))?
    .map_err(ApiError::from_embed_or_internal)?;

    Ok(Json(resp))
}

async fn embeddings_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<EmbeddingsResponse>, ApiError> {
    let validated = validate_embeddings_request(&state.model, &req).map_err(ApiError::from)?;

    let resp = tokio::task::spawn_blocking(move || {
        // Stateless: embeddings never touch the SQLite store.
        run_embeddings(
            state.embedder.as_ref(),
            &validated.texts,
            validated.input_type,
        )
    })
    .await
    .map_err(|e| ApiError::internal(anyhow::anyhow!("embeddings task join error: {e}")))?
    .map_err(ApiError::from_embed_or_internal)?;

    Ok(Json(resp))
}

/// HTTP error wrapper with status classification.
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn internal(err: anyhow::Error) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: format!("{err:#}"),
        }
    }

    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }

    /// Map provider/runtime failures: tokenizer-ish → 400, else 500.
    fn from_embed_or_internal(err: anyhow::Error) -> Self {
        let msg = format!("{err:#}");
        let lower = msg.to_ascii_lowercase();
        if lower.contains("tokenize")
            || (lower.contains("token") && lower.contains("reject"))
            || lower.contains("invalid input")
            || lower.contains("empty text")
        {
            Self::bad_request(msg)
        } else {
            Self::internal(err)
        }
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(value: anyhow::Error) -> Self {
        Self::internal(value)
    }
}

impl From<EmbeddingsValidationError> for ApiError {
    fn from(value: EmbeddingsValidationError) -> Self {
        match value {
            EmbeddingsValidationError::BadRequest(msg) => Self::bad_request(msg),
            EmbeddingsValidationError::ModelNotFound { .. } => Self::not_found(value.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        tracing::error!("request failed ({}): {}", self.status, self.message);
        (self.status, self.message).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{
        embed_in_batches, Embedder, LazyEmbedder, MockEmbedder, EMBED_SUB_BATCH_SIZE,
    };
    use crate::protocol::{EmbeddingInput, SyncRequest, UpsertItem};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new("mock", 8));
        let store = VectorStore::open_in_memory().unwrap();
        Arc::new(AppState {
            model: embedder.model_id().to_string(),
            embedder,
            store: Mutex::new(store),
        })
    }

    fn state_with(embedder: Arc<dyn Embedder>, model: &str) -> Arc<AppState> {
        Arc::new(AppState {
            model: model.to_string(),
            embedder,
            store: Mutex::new(VectorStore::open_in_memory().unwrap()),
        })
    }

    async fn body_json(res: axum::response::Response) -> serde_json::Value {
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn body_text(res: axum::response::Response) -> String {
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Records which embed path was used and each chunk size.
    struct RecordingEmbedder {
        model_id: String,
        dims: usize,
        calls: StdMutex<Vec<&'static str>>,
        chunk_sizes: StdMutex<Vec<usize>>,
        texts_seen: StdMutex<Vec<Vec<String>>>,
        fail_on: Option<&'static str>,
    }

    impl RecordingEmbedder {
        fn new(model_id: &str) -> Self {
            Self {
                model_id: model_id.into(),
                dims: 4,
                calls: StdMutex::new(Vec::new()),
                chunk_sizes: StdMutex::new(Vec::new()),
                texts_seen: StdMutex::new(Vec::new()),
                fail_on: None,
            }
        }

        fn embed_one(&self, text: &str) -> Vec<f32> {
            MockEmbedder::new(&self.model_id, self.dims)
                .embed_raw(&[text])
                .unwrap()
                .pop()
                .unwrap()
        }
    }

    impl Embedder for RecordingEmbedder {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, anyhow::Error> {
            self.calls.lock().unwrap().push("documents");
            self.chunk_sizes.lock().unwrap().push(texts.len());
            self.texts_seen
                .lock()
                .unwrap()
                .push(texts.iter().map(|s| (*s).to_string()).collect());
            Ok(texts.iter().map(|t| self.embed_one(t)).collect())
        }

        fn embed_query(&self, text: &str) -> Result<Vec<f32>, anyhow::Error> {
            self.calls.lock().unwrap().push("query");
            Ok(self.embed_one(text))
        }

        fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, anyhow::Error> {
            self.calls.lock().unwrap().push("raw");
            self.chunk_sizes.lock().unwrap().push(texts.len());
            self.texts_seen
                .lock()
                .unwrap()
                .push(texts.iter().map(|s| (*s).to_string()).collect());
            if let Some(bad) = self.fail_on {
                if texts.contains(&bad) {
                    anyhow::bail!("tokenizer rejected input");
                }
            }
            // Mimic production sub-batching at the leaf so tests can assert sizes
            // when calling embed_raw directly; `/v1/embeddings` also batches above.
            Ok(texts.iter().map(|t| self.embed_one(t)).collect())
        }
    }

    #[tokio::test]
    async fn health_ok_without_loading() {
        let loads = Arc::new(AtomicUsize::new(0));
        let loads2 = Arc::clone(&loads);
        let lazy = LazyEmbedder::testing("google/embeddinggemma-2:256", move || {
            loads2.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockEmbedder::new("google/embeddinggemma-2:256", 8)) as Box<dyn Embedder>)
        });
        assert!(!lazy.is_loaded());
        let state = state_with(Arc::new(lazy), "google/embeddinggemma-2:256");
        let app = router(state);
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["status"], "ok");
        assert_eq!(json["model"], "google/embeddinggemma-2:256");
        assert_eq!(json["ready"], false);
        assert_eq!(loads.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn sync_and_search_roundtrip() {
        let state = test_state();
        let app = router(Arc::clone(&state));

        let sync_req = SyncRequest {
            namespace: "/proj".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "a".into(),
                hash: "h".into(),
                text: "semantic search rust".into(),
            }],
            delete_ids: vec![],
        };
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/sync")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&sync_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let sync_json = body_json(res).await;
        assert_eq!(sync_json["synced"], 1);

        let app = router(state);
        let search_body = serde_json::json!({
            "namespace": "/proj",
            "query": "rust search",
            "limit": 5
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/search")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&search_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let search_json = body_json(res).await;
        assert_eq!(search_json["items"][0]["id"], "a");
    }

    #[tokio::test]
    async fn embeddings_single_string() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({
            "model": "mock",
            "input": "hello embeddings"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["object"], "list");
        assert_eq!(json["model"], "mock");
        assert_eq!(json["data"][0]["object"], "embedding");
        assert_eq!(json["data"][0]["index"], 0);
        assert!(!json["data"][0]["embedding"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn embeddings_array_preserves_indices() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({
            "model": "mock",
            "input": ["alpha", "beta", "gamma"],
            "encoding_format": "float"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["data"].as_array().unwrap().len(), 3);
        assert_eq!(json["data"][0]["index"], 0);
        assert_eq!(json["data"][1]["index"], 1);
        assert_eq!(json["data"][2]["index"], 2);
    }

    #[tokio::test]
    async fn embeddings_uses_raw_path_verbatim() {
        let rec = Arc::new(RecordingEmbedder::new("google/embeddinggemma-2:256"));
        let state = state_with(
            Arc::clone(&rec) as Arc<dyn Embedder>,
            "google/embeddinggemma-2:256",
        );
        let app = router(state);
        // Caller-supplied Gemma-style prefix must be passed through unchanged.
        let input = "title: none | text: my document";
        let body = serde_json::json!({
            "model": "google/embeddinggemma-2:256",
            "input": input
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(*rec.calls.lock().unwrap(), vec!["raw"]);
        assert_eq!(rec.texts_seen.lock().unwrap()[0], vec![input.to_string()]);
        // Sync still uses the document path (auto-prompting unchanged).
        let app = router(state_with(
            Arc::clone(&rec) as Arc<dyn Embedder>,
            "google/embeddinggemma-2:256",
        ));
        let sync_req = SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "1".into(),
                hash: "h".into(),
                text: "doc text".into(),
            }],
            delete_ids: vec![],
        };
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/sync")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&sync_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(rec.calls.lock().unwrap().contains(&"documents"));
    }

    #[tokio::test]
    async fn embeddings_omitted_model_uses_served() {
        let embedder: Arc<dyn Embedder> =
            Arc::new(MockEmbedder::new("google/embeddinggemma-2:256", 8));
        let state = state_with(embedder, "google/embeddinggemma-2:256");
        let app = router(state);
        let body = serde_json::json!({ "input": "hi" });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["model"], "google/embeddinggemma-2:256");
    }

    #[tokio::test]
    async fn embeddings_null_model_uses_served() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({ "model": null, "input": "hi" });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["model"], "mock");
    }

    #[tokio::test]
    async fn embeddings_matching_model_ok() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({ "model": "mock", "input": "hi" });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(body_json(res).await["model"], "mock");
    }

    #[tokio::test]
    async fn embeddings_model_mismatch_404() {
        let state = test_state();
        let app = router(state);
        // Alias is not accepted — must be exact canonical id.
        let body = serde_json::json!({
            "model": "embeddinggemma-2",
            "input": "hi"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn embeddings_dim_suffix_mismatch_404() {
        let embedder: Arc<dyn Embedder> =
            Arc::new(MockEmbedder::new("google/embeddinggemma-2:256", 8));
        let state = state_with(embedder, "google/embeddinggemma-2:256");
        let app = router(state);
        let body = serde_json::json!({
            "model": "google/embeddinggemma-2",
            "input": "hi"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
        let text = body_text(res).await;
        assert!(text.contains("not found"));
    }

    #[tokio::test]
    async fn embeddings_input_type_query() {
        let rec = Arc::new(RecordingEmbedder::new("mock"));
        let state = state_with(Arc::clone(&rec) as Arc<dyn Embedder>, "mock");
        let app = router(state);
        let body = serde_json::json!({
            "input": ["q1", "q2"],
            "input_type": "query"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["data"].as_array().unwrap().len(), 2);
        assert_eq!(*rec.calls.lock().unwrap(), vec!["query", "query"]);
    }

    #[tokio::test]
    async fn embeddings_input_type_document() {
        let rec = Arc::new(RecordingEmbedder::new("mock"));
        let state = state_with(Arc::clone(&rec) as Arc<dyn Embedder>, "mock");
        let app = router(state);
        let body = serde_json::json!({
            "input": ["d1", "d2"],
            "input_type": "document"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(*rec.calls.lock().unwrap(), vec!["documents"]);
        assert_eq!(
            rec.texts_seen.lock().unwrap()[0],
            vec!["d1".to_string(), "d2".to_string()]
        );
    }

    #[tokio::test]
    async fn embeddings_input_type_omitted_is_raw() {
        let rec = Arc::new(RecordingEmbedder::new("mock"));
        let state = state_with(Arc::clone(&rec) as Arc<dyn Embedder>, "mock");
        let app = router(state);
        let body = serde_json::json!({ "input": "verbatim" });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(*rec.calls.lock().unwrap(), vec!["raw"]);
    }

    #[tokio::test]
    async fn embeddings_input_type_invalid_400() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({
            "input": "x",
            "input_type": "passage"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let text = body_text(res).await;
        assert!(text.contains("input_type"));
    }

    #[tokio::test]
    async fn embeddings_empty_array_400() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({
            "model": "mock",
            "input": []
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn embeddings_unsupported_encoding_400() {
        let state = test_state();
        let app = router(state);
        let body = serde_json::json!({
            "model": "mock",
            "input": "x",
            "encoding_format": "base64"
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn embeddings_tokenizer_rejection_400() {
        let mut rec = RecordingEmbedder::new("mock");
        rec.fail_on = Some("BAD");
        let state = state_with(Arc::new(rec), "mock");
        let app = router(state);
        let body = serde_json::json!({
            "model": "mock",
            "input": ["ok", "BAD"]
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn embeddings_stateless_no_store_writes() {
        let store = VectorStore::open_in_memory().unwrap();
        assert_eq!(store.count("/any").unwrap(), 0);
        let state = Arc::new(AppState {
            model: "mock".into(),
            embedder: Arc::new(MockEmbedder::new("mock", 8)),
            store: Mutex::new(store),
        });
        let app = router(Arc::clone(&state));
        let body = serde_json::json!({
            "model": "mock",
            "input": ["a", "b", "c"]
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let store = state.store.lock().unwrap();
        assert_eq!(store.count("/any").unwrap(), 0);
        // No namespaces created either.
        assert_eq!(store.count("").unwrap(), 0);
    }

    #[tokio::test]
    async fn embeddings_sub_batches_large_input() {
        let rec = Arc::new(RecordingEmbedder::new("mock"));
        let state = state_with(Arc::clone(&rec) as Arc<dyn Embedder>, "mock");
        let app = router(state);
        let n = EMBED_SUB_BATCH_SIZE + EMBED_SUB_BATCH_SIZE / 2;
        let inputs: Vec<String> = (0..n).map(|i| format!("t{i}")).collect();
        let body = serde_json::json!({
            "model": "mock",
            "input": inputs
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json = body_json(res).await;
        assert_eq!(json["data"].as_array().unwrap().len(), n);
        assert_eq!(json["data"][n - 1]["index"], n - 1);
        let sizes = rec.chunk_sizes.lock().unwrap().clone();
        assert!(
            sizes.len() >= 2,
            "expected multiple sub-batches, got {sizes:?}"
        );
        assert!(sizes.iter().all(|&s| s <= EMBED_SUB_BATCH_SIZE));
        assert_eq!(sizes.iter().sum::<usize>(), n);
    }

    #[tokio::test]
    async fn idle_unload_reload_lifecycle_via_health() {
        let loads = Arc::new(AtomicUsize::new(0));
        let loads2 = Arc::clone(&loads);
        let lazy = LazyEmbedder::testing("mock", move || {
            loads2.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockEmbedder::new("mock", 8)) as Box<dyn Embedder>)
        });
        // Expose testing helpers via Arc before erasure — keep concrete for unload.
        // Use TestingLazyEmbedder through Embedder trait for HTTP; unload via trait.
        let lazy = Arc::new(lazy);
        let state = state_with(Arc::clone(&lazy) as Arc<dyn Embedder>, "mock");

        let app = router(Arc::clone(&state));
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let h = body_json(health).await;
        assert_eq!(h["ready"], false);
        assert_eq!(loads.load(Ordering::SeqCst), 0);

        let app = router(Arc::clone(&state));
        let body = serde_json::json!({"model":"mock","input":"wake"});
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let app = router(Arc::clone(&state));
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(body_json(health).await["ready"], true);

        lazy.force_last_idle_ago(Duration::from_secs(120));
        assert!(lazy.try_unload_idle(Duration::from_secs(60)));

        let app = router(Arc::clone(&state));
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(body_json(health).await["ready"], false);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let app = router(state);
        let body = serde_json::json!({"model":"mock","input":"again"});
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn embedding_input_roundtrip() {
        let req = EmbeddingsRequest {
            model: Some("m".into()),
            input: EmbeddingInput::Texts(vec!["a".into()]),
            encoding_format: None,
            input_type: Some("document".into()),
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["input"][0], "a");
        assert_eq!(v["model"], "m");
        assert_eq!(v["input_type"], "document");
    }

    #[test]
    fn batch_helper_used_by_ops() {
        let owned: Vec<String> = (0..5).map(|i| format!("{i}")).collect();
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let mut sizes = Vec::new();
        let out = embed_in_batches(&refs, 2, |chunk| {
            sizes.push(chunk.len());
            Ok(chunk.iter().map(|_| vec![1.0]).collect())
        })
        .unwrap();
        assert_eq!(sizes, vec![2, 2, 1]);
        assert_eq!(out.len(), 5);
    }
}
