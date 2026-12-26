//! End-to-end embeddings with the mock embedder (no model download).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use magpie::cli::embed_once;
use magpie::embed::{Embedder, MockEmbedder, EMBED_SUB_BATCH_SIZE};
use magpie::ops::{run_embeddings, ValidatedEmbeddings};
use magpie::protocol::{
    EmbeddingInput, EmbeddingInputType, EmbeddingVector, EmbeddingsRequest, EncodingFormat,
};
use magpie::server::{router, AppState};
use tower::ServiceExt;

fn mock() -> MockEmbedder {
    MockEmbedder::new("integration-mock", 32)
}

#[test]
fn cli_embed_matches_http_shape() {
    let embedder = mock();
    let req = EmbeddingsRequest {
        model: Some("integration-mock".into()),
        input: EmbeddingInput::Texts(vec!["alpha".into(), "beta".into()]),
        encoding_format: Some("float".into()),
        input_type: Some("document".into()),
        dimensions: None,
        user: None,
    };
    let resp = embed_once("integration-mock", &embedder, &req).unwrap();
    assert_eq!(resp.object, "list");
    assert_eq!(resp.model, "integration-mock");
    assert_eq!(resp.data.len(), 2);
    assert_eq!(resp.data[0].index, 0);
    assert_eq!(resp.data[1].index, 1);
    assert!(matches!(&resp.data[0].embedding, EmbeddingVector::Float(v) if v.len() == 32));
}

#[test]
fn cli_embed_model_mismatch() {
    let embedder = mock();
    let req = EmbeddingsRequest {
        model: Some("other-model".into()),
        input: EmbeddingInput::Text("x".into()),
        encoding_format: None,
        input_type: None,
        dimensions: None,
        user: None,
    };
    let err = embed_once("integration-mock", &embedder, &req).unwrap_err();
    assert!(err.to_string().contains("not found"));
}

#[test]
fn cli_embed_input_types() {
    let embedder = mock();
    for input_type in [None, Some("query"), Some("document")] {
        let req = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("hello".into()),
            encoding_format: None,
            input_type: input_type.map(str::to_string),
            dimensions: None,
            user: None,
        };
        let resp = embed_once("integration-mock", &embedder, &req).unwrap();
        assert_eq!(resp.data.len(), 1);
    }
}

#[test]
fn embeddings_sub_batch_preserves_order() {
    let embedder = mock();
    let n = EMBED_SUB_BATCH_SIZE + 3;
    let texts: Vec<String> = (0..n).map(|i| format!("item-{i}")).collect();
    let resp = run_embeddings(
        &embedder,
        &ValidatedEmbeddings {
            texts,
            input_type: EmbeddingInputType::Raw,
            encoding_format: EncodingFormat::Float,
            dimensions: None,
        },
    )
    .unwrap();
    assert_eq!(resp.data.len(), n);
    for (i, row) in resp.data.iter().enumerate() {
        assert_eq!(row.index, i);
    }
}

#[tokio::test]
async fn http_health_and_embeddings() {
    let embedder: Arc<dyn Embedder> = Arc::new(mock());
    let state = Arc::new(AppState {
        model: embedder.model_id().to_string(),
        embedder,
    });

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
    let embedder: Arc<dyn Embedder> = Arc::new(mock());
    let state = Arc::new(AppState {
        model: embedder.model_id().to_string(),
        embedder,
    });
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
