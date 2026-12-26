//! End-to-end embeddings with the mock embedder (no model download).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use magpie::embed::{MockEmbedder, PromptStyle};
use magpie::ops::embed_once;
use magpie::protocol::{EmbeddingInput, EmbeddingVector, EmbeddingsRequest};
use magpie::server::router;
use magpie::worker::EmbedWorker;
use tower::ServiceExt;

fn mock() -> EmbedWorker {
    EmbedWorker::with_loader("integration-mock", PromptStyle::None, None, || {
        Ok(Box::new(MockEmbedder::new(32)))
    })
}

#[test]
fn cli_embed_matches_http_shape() {
    let worker = mock();
    let req = EmbeddingsRequest {
        model: Some("integration-mock".into()),
        input: EmbeddingInput::Texts(vec!["alpha".into(), "beta".into()]),
        encoding_format: Some("float".into()),
        input_type: Some("document".into()),
        dimensions: None,
        user: None,
    };
    let resp = embed_once(&worker, &req).unwrap();
    assert_eq!(resp.object, "list");
    assert_eq!(resp.model, "integration-mock");
    assert_eq!(resp.data.len(), 2);
    assert_eq!(resp.data[0].index, 0);
    assert_eq!(resp.data[1].index, 1);
    assert!(matches!(&resp.data[0].embedding, EmbeddingVector::Float(v) if v.len() == 32));
}

#[test]
fn cli_embed_model_mismatch() {
    let worker = mock();
    let req = EmbeddingsRequest {
        model: Some("other-model".into()),
        input: EmbeddingInput::Text("x".into()),
        encoding_format: None,
        input_type: None,
        dimensions: None,
        user: None,
    };
    let err = embed_once(&worker, &req).unwrap_err();
    assert!(err.to_string().contains("not found"));
}

#[test]
fn cli_embed_input_types() {
    let worker = mock();
    for input_type in [None, Some("query"), Some("document")] {
        let req = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("hello".into()),
            encoding_format: None,
            input_type: input_type.map(str::to_string),
            dimensions: None,
            user: None,
        };
        let resp = embed_once(&worker, &req).unwrap();
        assert_eq!(resp.data.len(), 1);
    }
}

#[tokio::test]
async fn http_health_and_embeddings() {
    let state = Arc::new(mock());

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
    assert_eq!(health.status(), StatusCode::OK);
    let health_json: serde_json::Value =
        serde_json::from_slice(&health.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["model"], "integration-mock");

    let app = router(Arc::clone(&state));
    let body = serde_json::json!({
        "model": "integration-mock",
        "input": ["one", "two"],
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
    let json: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["model"], "integration-mock");
    assert_eq!(json["data"].as_array().unwrap().len(), 2);

    // Alias must not match the canonical served id.
    let app = router(state);
    let body = serde_json::json!({
        "model": "qwen3-embedding-0.6b",
        "input": "x"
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
async fn http_sync_and_search_removed() {
    let state = Arc::new(mock());
    for path in ["/sync", "/search"] {
        let app = router(Arc::clone(&state));
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }
}
