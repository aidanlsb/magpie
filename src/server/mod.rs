//! Warm local HTTP server (`magpie serve`).

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tracing::info;

use crate::embed::Embedder;
use crate::ops::{run_search, run_sync};
use crate::protocol::{HealthResponse, SearchRequest, SearchResponse, SyncRequest, SyncResponse};
use crate::store::VectorStore;

/// Shared application state for the HTTP server.
pub struct AppState {
    pub embedder: Arc<dyn Embedder>,
    pub store: Mutex<VectorStore>,
    pub model: String,
    pub ready: bool,
}

/// Build the Magpie HTTP router.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/sync", post(sync_handler))
        .route("/search", post(search_handler))
        .with_state(state)
}

/// Serve until SIGINT/SIGTERM.
pub async fn serve(addr: SocketAddr, state: Arc<AppState>) -> Result<()> {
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
    Json(HealthResponse {
        status: if state.ready {
            "ok".into()
        } else {
            "starting".into()
        },
        model: state.model.clone(),
        ready: state.ready,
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
    .map_err(|e| ApiError(anyhow::anyhow!("sync task join error: {e}")))?
    .map_err(ApiError::from)?;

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
    .map_err(|e| ApiError(anyhow::anyhow!("search task join error: {e}")))?
    .map_err(ApiError::from)?;

    Ok(Json(resp))
}

/// HTTP error wrapper.
pub struct ApiError(anyhow::Error);

impl From<anyhow::Error> for ApiError {
    fn from(value: anyhow::Error) -> Self {
        Self(value)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let msg = format!("{:#}", self.0);
        tracing::error!("request failed: {msg}");
        (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::MockEmbedder;
    use crate::protocol::{SyncRequest, UpsertItem};
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new("mock", 8));
        let store = VectorStore::open_in_memory().unwrap();
        Arc::new(AppState {
            model: embedder.model_id().to_string(),
            embedder,
            store: Mutex::new(store),
            ready: true,
        })
    }

    async fn body_json(res: axum::response::Response) -> serde_json::Value {
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn health_ok() {
        let app = router(test_state());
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
        assert_eq!(json["ready"], true);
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
}
