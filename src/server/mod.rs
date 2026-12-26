//! Local HTTP server (`magpie serve`).

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tracing::info;

use crate::ops::{embeddings_response, validate_embeddings_request, EmbedError};
use crate::protocol::{
    EmbeddingsRequest, EmbeddingsResponse, ErrorDetail, ErrorResponse, HealthResponse,
};
use crate::worker::EmbedWorker;

/// Build the Magpie HTTP router.
pub fn router(worker: Arc<EmbedWorker>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/embeddings", post(embeddings_handler))
        .with_state(worker)
}

/// Serve until SIGINT/SIGTERM.
pub async fn serve(addr: SocketAddr, worker: Arc<EmbedWorker>) -> Result<()> {
    let app = router(worker);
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

async fn health(State(worker): State<Arc<EmbedWorker>>) -> Json<HealthResponse> {
    // Never loads the model or waits for it.
    Json(HealthResponse {
        status: "ok".into(),
        model: worker.model_id().to_string(),
        ready: worker.is_loaded(),
    })
}

async fn embeddings_handler(
    State(worker): State<Arc<EmbedWorker>>,
    req: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Json<EmbeddingsResponse>, ApiError> {
    let Json(req) = req?;
    let request = validate_embeddings_request(worker.model_id(), &req)?;
    let vectors = worker.embed(&request).await?;
    Ok(Json(embeddings_response(
        worker.model_id(),
        vectors,
        request.encoding_format,
    )))
}

/// HTTP error wrapper with status classification.
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl From<JsonRejection> for ApiError {
    fn from(value: JsonRejection) -> Self {
        Self {
            status: value.status(),
            message: value.body_text(),
        }
    }
}

impl From<EmbedError> for ApiError {
    fn from(value: EmbedError) -> Self {
        let status = match value {
            EmbedError::BadRequest(_) => StatusCode::BAD_REQUEST,
            EmbedError::ModelNotFound { .. } => StatusCode::NOT_FOUND,
            EmbedError::Overloaded => StatusCode::SERVICE_UNAVAILABLE,
            EmbedError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self {
            status,
            message: value.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        tracing::error!("request failed ({}): {}", self.status, self.message);
        let kind = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let code = (self.status == StatusCode::NOT_FOUND).then(|| "model_not_found".into());
        let body = ErrorResponse {
            error: ErrorDetail {
                message: self.message,
                kind: kind.into(),
                param: None,
                code,
            },
        };
        (self.status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{MockEmbedder, PromptStyle};
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    const MODEL: &str = "google/embeddinggemma-2:256";

    fn worker() -> Arc<EmbedWorker> {
        Arc::new(EmbedWorker::with_loader(
            MODEL,
            PromptStyle::EmbeddingGemma2,
            None,
            || Ok(Box::new(MockEmbedder::new(8))),
        ))
    }

    async fn send(worker: &Arc<EmbedWorker>, req: Request<Body>) -> (StatusCode, Value) {
        let res = router(Arc::clone(worker)).oneshot(req).await.unwrap();
        let status = res.status();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    async fn post(worker: &Arc<EmbedWorker>, body: impl ToString) -> (StatusCode, Value) {
        let req = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        send(worker, req).await
    }

    async fn health(worker: &Arc<EmbedWorker>) -> Value {
        let req = Request::get("/health").body(Body::empty()).unwrap();
        let (status, json) = send(worker, req).await;
        assert_eq!(status, StatusCode::OK);
        json
    }

    /// The mock's vector for `text`, as the response writes it.
    fn vector(text: &str) -> Value {
        let vector = MockEmbedder::new(8).embed_one(text);
        serde_json::from_str(&serde_json::to_string(&vector).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn health_reports_readiness_without_loading() {
        let worker = worker();
        let not_ready = json!({"status": "ok", "model": MODEL, "ready": false});
        assert_eq!(health(&worker).await, not_ready);
        assert_eq!(health(&worker).await, not_ready);
        post(&worker, json!({"input": "wake"})).await;
        assert_eq!(health(&worker).await["ready"], true);
    }

    #[tokio::test]
    async fn health_answers_while_the_model_loads() {
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let (start, started) = std::sync::mpsc::channel();
        let worker = Arc::new(EmbedWorker::with_loader(
            MODEL,
            PromptStyle::None,
            None,
            move || {
                start.send(())?;
                finished.recv()?;
                Ok(Box::new(MockEmbedder::new(8)))
            },
        ));
        // One runtime thread: a health check that blocked would hang the test.
        let request = tokio::spawn({
            let worker = Arc::clone(&worker);
            async move { post(&worker, json!({"input": "wake"})).await }
        });
        while started.try_recv().is_err() {
            tokio::task::yield_now().await;
        }
        assert_eq!(health(&worker).await["ready"], false);
        finish.send(()).unwrap();
        assert_eq!(request.await.unwrap().0, StatusCode::OK);
        assert_eq!(health(&worker).await["ready"], true);
    }

    #[tokio::test]
    async fn single_string() {
        let (status, json) = post(&worker(), json!({"model": MODEL, "input": "hi"})).await;
        assert_eq!(status, StatusCode::OK);
        let row = json!({"object": "embedding", "index": 0, "embedding": vector("hi")});
        assert_eq!(
            json,
            json!({"object": "list", "model": MODEL, "data": [row]})
        );
    }

    #[tokio::test]
    async fn input_type_selects_the_prompt() {
        for (input_type, embedded) in [
            (json!(null), "hi"),
            (json!("query"), "task: search result | query: hi"),
            (json!("document"), "title: none | text: hi"),
        ] {
            let body = json!({"input": ["hi", "hi"], "input_type": input_type});
            let (status, json) = post(&worker(), body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(json["data"][0]["embedding"], vector(embedded));
            assert_eq!(json["data"][1]["embedding"], vector(embedded));
        }
    }

    #[tokio::test]
    async fn omitted_or_null_model_uses_served() {
        for body in [
            json!({"input": "hi"}),
            json!({"model": null, "input": "hi"}),
        ] {
            let (status, json) = post(&worker(), body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(json["model"], MODEL);
        }
    }

    #[tokio::test]
    async fn model_must_be_the_exact_served_id() {
        for model in ["embeddinggemma-2", "google/embeddinggemma-2"] {
            let (status, json) = post(&worker(), json!({"model": model, "input": "hi"})).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            let error = &json["error"];
            assert_eq!(error["code"], "model_not_found");
            assert_eq!(error["type"], "invalid_request_error");
            assert!(error["message"].as_str().unwrap().contains("not found"));
        }
    }

    #[tokio::test]
    async fn input_longer_than_one_call_keeps_its_order() {
        let texts: Vec<String> = (0..MockEmbedder::CALL_TEXTS * 2 + 1)
            .map(|i| format!("text {i}"))
            .collect();
        let (status, json) = post(&worker(), json!({"input": texts})).await;
        assert_eq!(status, StatusCode::OK);
        let rows = json["data"].as_array().unwrap();
        assert_eq!(rows.len(), texts.len());
        for (i, (row, text)) in rows.iter().zip(&texts).enumerate() {
            assert_eq!(row["index"], i);
            assert_eq!(row["embedding"], vector(text));
        }
    }

    #[tokio::test]
    async fn invalid_requests_get_json_errors() {
        for (body, status, message) in [
            (r#"{"input":"x","dimensions":4}"#, 400, "served size 8"),
            (r#"{"input":"x","input_type":"passage"}"#, 400, "input_type"),
            (
                r#"{"input":"x","encoding_format":"int8"}"#,
                400,
                "encoding_format",
            ),
            (r#"{"input":[]}"#, 400, "empty array"),
            (r#"{"input":"x","unknown":1}"#, 422, "unknown field"),
            (r#"{"input":[1,2]}"#, 422, "array of strings"),
            ("not json", 400, "JSON"),
        ] {
            let (got, json) = post(&worker(), body).await;
            assert_eq!(got, status, "{body}");
            assert_eq!(json["error"]["type"], "invalid_request_error");
            assert!(json["error"]["message"].as_str().unwrap().contains(message));
        }
    }

    #[tokio::test]
    async fn model_failures_are_server_errors() {
        let worker = Arc::new(EmbedWorker::with_loader(
            MODEL,
            PromptStyle::None,
            None,
            || anyhow::bail!("tokenizer missing"),
        ));
        let (status, json) = post(&worker, json!({"input": "hi"})).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(json["error"]["type"], "server_error");
        assert_eq!(
            ApiError::from(EmbedError::Overloaded).status,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
}
