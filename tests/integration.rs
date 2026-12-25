//! End-to-end sync/search with the mock embedder (no model download).

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use magpie::embed::{Embedder, MockEmbedder};
use magpie::ops::{run_search, run_sync};
use magpie::protocol::{SearchRequest, SyncRequest, UpsertItem};
use magpie::server::{router, AppState};
use magpie::store::VectorStore;
use tower::ServiceExt;

fn mock() -> MockEmbedder {
    MockEmbedder::new("integration-mock", 32)
}

#[test]
fn batched_full_sync_preserves_unmentioned_ids() {
    let store = VectorStore::open_in_memory().unwrap();
    let embedder = mock();

    let batch1 = SyncRequest {
        namespace: "/repo".into(),
        full: true,
        upsert: vec![
            UpsertItem {
                id: "a".into(),
                hash: "1".into(),
                text: "alpha".into(),
            },
            UpsertItem {
                id: "b".into(),
                hash: "2".into(),
                text: "beta".into(),
            },
        ],
        delete_ids: vec![],
    };
    run_sync(&store, &embedder, &batch1).unwrap();

    let batch2 = SyncRequest {
        namespace: "/repo".into(),
        full: true,
        upsert: vec![UpsertItem {
            id: "c".into(),
            hash: "3".into(),
            text: "gamma".into(),
        }],
        delete_ids: vec!["b".into()],
    };
    let resp = run_sync(&store, &embedder, &batch2).unwrap();
    assert_eq!(resp.synced, 1);
    assert_eq!(resp.deleted, 1);
    assert_eq!(store.count("/repo").unwrap(), 2);
    assert!(store.get_meta("/repo", "a").unwrap().is_some());
    assert!(store.get_meta("/repo", "b").unwrap().is_none());
    assert!(store.get_meta("/repo", "c").unwrap().is_some());
}

#[test]
fn search_empty_candidates_returns_empty() {
    let store = VectorStore::open_in_memory().unwrap();
    let embedder = mock();
    run_sync(
        &store,
        &embedder,
        &SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "x".into(),
                hash: "h".into(),
                text: "text".into(),
            }],
            delete_ids: vec![],
        },
    )
    .unwrap();

    let resp = run_search(
        &store,
        &embedder,
        &SearchRequest {
            namespace: "/ns".into(),
            query: "text".into(),
            limit: Some(10),
            candidate_ids: Some(vec![]),
        },
    )
    .unwrap();
    assert!(resp.items.is_empty());
}

#[tokio::test]
async fn http_health_sync_search() {
    let embedder: Arc<dyn Embedder> = Arc::new(mock());
    let state = Arc::new(AppState {
        model: embedder.model_id().to_string(),
        embedder,
        store: Mutex::new(VectorStore::open_in_memory().unwrap()),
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

    let app = router(Arc::clone(&state));
    let sync_body = serde_json::json!({
        "namespace": "/http",
        "upsert": [{"id": "1", "hash": "h", "text": "vectors in sqlite"}],
        "delete_ids": []
    });
    let sync_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/sync")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&sync_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sync_res.status(), StatusCode::OK);
    let sync_json: serde_json::Value =
        serde_json::from_slice(&sync_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(sync_json["synced"], 1);

    let app = router(state);
    let search_body = serde_json::json!({
        "namespace": "/http",
        "query": "sqlite vectors",
        "limit": 5
    });
    let search_res = app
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
    assert_eq!(search_res.status(), StatusCode::OK);
    let search_json: serde_json::Value =
        serde_json::from_slice(&search_res.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(search_json["items"][0]["id"], "1");
}

#[tokio::test]
async fn http_v1_embeddings() {
    let embedder: Arc<dyn Embedder> =
        Arc::new(MockEmbedder::new("google/embeddinggemma-2:256", 16));
    let state = Arc::new(AppState {
        model: "google/embeddinggemma-2:256".into(),
        embedder,
        store: Mutex::new(VectorStore::open_in_memory().unwrap()),
    });

    let app = router(Arc::clone(&state));
    let body = serde_json::json!({
        "model": "google/embeddinggemma-2:256",
        "input": ["one", "two"]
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
    assert_eq!(json["model"], "google/embeddinggemma-2:256");
    assert_eq!(json["data"].as_array().unwrap().len(), 2);

    // Alias must not match the canonical served id.
    let app = router(state);
    let body = serde_json::json!({
        "model": "embeddinggemma-2",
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
