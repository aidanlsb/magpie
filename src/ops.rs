//! Sync, search, and embeddings orchestration shared by CLI and HTTP.

use anyhow::Result;

use crate::embed::{embed_in_batches, Embedder, EMBED_SUB_BATCH_SIZE};
use crate::protocol::{
    EmbeddingData, EmbeddingInputType, EmbeddingsRequest, EmbeddingsResponse, SearchItem,
    SearchRequest, SearchResponse, SyncRequest, SyncResponse,
};
use crate::store::{cosine_similarity, truncate_snippet, VectorStore};

const SNIPPET_MAX_CHARS: usize = 240;

/// Apply a sync request: delete_ids then upsert (skipping unchanged hash+model).
pub fn run_sync(
    store: &VectorStore,
    embedder: &dyn Embedder,
    req: &SyncRequest,
) -> Result<SyncResponse> {
    let mut deleted = 0usize;
    for id in &req.delete_ids {
        if store.delete(&req.namespace, id)? {
            deleted += 1;
        }
    }

    let model = embedder.model_id();
    let mut to_embed: Vec<(usize, &str)> = Vec::new();

    for (i, item) in req.upsert.iter().enumerate() {
        if let Some(meta) = store.get_meta(&req.namespace, &item.id)? {
            if meta.hash == item.hash && meta.model == model {
                continue;
            }
        }
        to_embed.push((i, item.text.as_str()));
    }

    let mut synced = 0usize;
    if !to_embed.is_empty() {
        let texts: Vec<&str> = to_embed.iter().map(|(_, t)| *t).collect();
        let vectors = embedder.embed_documents(&texts)?;
        if vectors.len() != texts.len() {
            anyhow::bail!(
                "embedder returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            );
        }
        for ((idx, _), vector) in to_embed.into_iter().zip(vectors) {
            let item = &req.upsert[idx];
            let snippet = truncate_snippet(&item.text, SNIPPET_MAX_CHARS);
            store.upsert(
                &req.namespace,
                &item.id,
                &item.hash,
                model,
                Some(&snippet),
                &vector,
            )?;
            synced += 1;
        }
    }

    // `full` is intentionally ignored for namespace wiping: callers may split
    // a full rebuild across many batches and rely on explicit delete_ids.
    let _ = req.full;

    Ok(SyncResponse { synced, deleted })
}

/// Run a semantic search against a namespace.
pub fn run_search(
    store: &VectorStore,
    embedder: &dyn Embedder,
    req: &SearchRequest,
) -> Result<SearchResponse> {
    let limit = req.effective_limit();
    if limit == 0 {
        return Ok(SearchResponse { items: Vec::new() });
    }

    if let Some(ids) = req.candidate_ids.as_ref() {
        if ids.is_empty() {
            return Ok(SearchResponse { items: Vec::new() });
        }
    }

    let query_vec = embedder.embed_query(&req.query)?;
    let candidates = store.load_vectors(&req.namespace, req.candidate_ids.as_deref())?;

    let mut scored: Vec<SearchItem> = candidates
        .into_iter()
        .map(|c| {
            let score = cosine_similarity(&query_vec, &c.embedding);
            SearchItem {
                id: c.id,
                score,
                snippet: c.snippet,
            }
        })
        .collect();

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(limit);

    Ok(SearchResponse { items: scored })
}

/// OpenAI-compatible embeddings in bounded sub-batches.
///
/// Stateless — does not touch the vector store. Caller must already have
/// validated `model`, `encoding_format`, and `input_type`.
pub fn run_embeddings(
    embedder: &dyn Embedder,
    texts: &[String],
    input_type: EmbeddingInputType,
) -> Result<EmbeddingsResponse> {
    let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
    let vectors = match input_type {
        EmbeddingInputType::Raw => embed_in_batches(&refs, EMBED_SUB_BATCH_SIZE, |chunk| {
            embedder.embed_raw(chunk)
        })?,
        EmbeddingInputType::Document => embed_in_batches(&refs, EMBED_SUB_BATCH_SIZE, |chunk| {
            embedder.embed_documents(chunk)
        })?,
        EmbeddingInputType::Query => {
            // Same query path as `/search` (one text at a time).
            let mut out = Vec::with_capacity(refs.len());
            for text in &refs {
                out.push(embedder.embed_query(text)?);
            }
            out
        }
    };
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingData {
            object: "embedding".into(),
            index,
            embedding,
        })
        .collect();
    Ok(EmbeddingsResponse {
        object: "list".into(),
        model: embedder.model_id().to_string(),
        data,
    })
}

/// Validated `/v1/embeddings` payload ready for [`run_embeddings`].
pub struct ValidatedEmbeddings {
    pub texts: Vec<String>,
    pub input_type: EmbeddingInputType,
}

/// Validate an embeddings request against the served canonical model id.
pub fn validate_embeddings_request(
    served_model: &str,
    req: &EmbeddingsRequest,
) -> Result<ValidatedEmbeddings, EmbeddingsValidationError> {
    if let Some(requested) = req.model.as_deref() {
        if requested != served_model {
            return Err(EmbeddingsValidationError::ModelNotFound {
                requested: requested.to_string(),
                served: served_model.to_string(),
            });
        }
    }
    if let Some(fmt) = req.encoding_format.as_deref() {
        if fmt != "float" {
            return Err(EmbeddingsValidationError::BadRequest(format!(
                "unsupported encoding_format '{fmt}' (only 'float' is supported)"
            )));
        }
    }
    let input_type = match req.input_type.as_deref() {
        None => EmbeddingInputType::Raw,
        Some("query") => EmbeddingInputType::Query,
        Some("document") => EmbeddingInputType::Document,
        Some(other) => {
            return Err(EmbeddingsValidationError::BadRequest(format!(
                "unsupported input_type '{other}' (expected 'query', 'document', or omit)"
            )));
        }
    };
    let texts = match &req.input {
        crate::protocol::EmbeddingInput::Text(s) => vec![s.clone()],
        crate::protocol::EmbeddingInput::Texts(v) if v.is_empty() => {
            return Err(EmbeddingsValidationError::BadRequest(
                "input must not be an empty array".into(),
            ));
        }
        crate::protocol::EmbeddingInput::Texts(v) => v.clone(),
    };
    Ok(ValidatedEmbeddings { texts, input_type })
}

/// Client-facing validation failure for `/v1/embeddings`.
#[derive(Debug)]
pub enum EmbeddingsValidationError {
    BadRequest(String),
    ModelNotFound { requested: String, served: String },
}

impl std::fmt::Display for EmbeddingsValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(msg) => write!(f, "{msg}"),
            Self::ModelNotFound { requested, served } => {
                write!(f, "model '{requested}' not found (serving '{served}')")
            }
        }
    }
}

impl std::error::Error for EmbeddingsValidationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::MockEmbedder;
    use crate::protocol::UpsertItem;

    fn setup() -> (VectorStore, MockEmbedder) {
        (
            VectorStore::open_in_memory().unwrap(),
            MockEmbedder::new("mock-v1", 16),
        )
    }

    #[test]
    fn sync_skips_matching_hash_and_model() {
        let (store, embedder) = setup();
        let req = SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "1".into(),
                hash: "sha256:aaa".into(),
                text: "hello world".into(),
            }],
            delete_ids: vec![],
        };
        let r1 = run_sync(&store, &embedder, &req).unwrap();
        assert_eq!(r1.synced, 1);
        let r2 = run_sync(&store, &embedder, &req).unwrap();
        assert_eq!(r2.synced, 0);
        assert_eq!(store.count("/ns").unwrap(), 1);
    }

    #[test]
    fn sync_reembeds_on_hash_or_model_change() {
        let (store, embedder) = setup();
        let mut req = SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![UpsertItem {
                id: "1".into(),
                hash: "sha256:aaa".into(),
                text: "hello".into(),
            }],
            delete_ids: vec![],
        };
        assert_eq!(run_sync(&store, &embedder, &req).unwrap().synced, 1);

        req.upsert[0].hash = "sha256:bbb".into();
        req.upsert[0].text = "hello changed".into();
        assert_eq!(run_sync(&store, &embedder, &req).unwrap().synced, 1);

        let other = MockEmbedder::new("mock-v2", 16);
        req.upsert[0].hash = "sha256:bbb".into();
        assert_eq!(run_sync(&store, &other, &req).unwrap().synced, 1);
    }

    #[test]
    fn full_true_does_not_wipe_unmentioned() {
        let (store, embedder) = setup();
        let first = SyncRequest {
            namespace: "/ns".into(),
            full: true,
            upsert: vec![
                UpsertItem {
                    id: "keep".into(),
                    hash: "h1".into(),
                    text: "keep me".into(),
                },
                UpsertItem {
                    id: "later".into(),
                    hash: "h2".into(),
                    text: "delete me later".into(),
                },
            ],
            delete_ids: vec![],
        };
        run_sync(&store, &embedder, &first).unwrap();

        let batch = SyncRequest {
            namespace: "/ns".into(),
            full: true,
            upsert: vec![UpsertItem {
                id: "keep".into(),
                hash: "h1".into(),
                text: "keep me".into(),
            }],
            delete_ids: vec![],
        };
        run_sync(&store, &embedder, &batch).unwrap();
        assert_eq!(store.count("/ns").unwrap(), 2);

        let delete = SyncRequest {
            namespace: "/ns".into(),
            full: true,
            upsert: vec![],
            delete_ids: vec!["later".into()],
        };
        let resp = run_sync(&store, &embedder, &delete).unwrap();
        assert_eq!(resp.deleted, 1);
        assert_eq!(store.count("/ns").unwrap(), 1);
    }

    #[test]
    fn search_ranks_and_filters_candidates() {
        let (store, embedder) = setup();
        let sync = SyncRequest {
            namespace: "/ns".into(),
            full: false,
            upsert: vec![
                UpsertItem {
                    id: "cat".into(),
                    hash: "1".into(),
                    text: "fluffy orange cat".into(),
                },
                UpsertItem {
                    id: "dog".into(),
                    hash: "2".into(),
                    text: "loyal brown dog".into(),
                },
                UpsertItem {
                    id: "bird".into(),
                    hash: "3".into(),
                    text: "singing blue bird".into(),
                },
            ],
            delete_ids: vec![],
        };
        run_sync(&store, &embedder, &sync).unwrap();

        let all = run_search(
            &store,
            &embedder,
            &SearchRequest {
                namespace: "/ns".into(),
                query: "orange cat".into(),
                limit: Some(10),
                candidate_ids: None,
            },
        )
        .unwrap();
        assert_eq!(all.items.len(), 3);
        assert!(all.items[0].score >= all.items[1].score);

        let empty = run_search(
            &store,
            &embedder,
            &SearchRequest {
                namespace: "/ns".into(),
                query: "cat".into(),
                limit: Some(10),
                candidate_ids: Some(vec![]),
            },
        )
        .unwrap();
        assert!(empty.items.is_empty());

        let filtered = run_search(
            &store,
            &embedder,
            &SearchRequest {
                namespace: "/ns".into(),
                query: "cat".into(),
                limit: Some(10),
                candidate_ids: Some(vec!["dog".into(), "bird".into()]),
            },
        )
        .unwrap();
        assert_eq!(filtered.items.len(), 2);
        assert!(filtered
            .items
            .iter()
            .all(|i| i.id == "dog" || i.id == "bird"));
    }
}
