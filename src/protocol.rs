//! Shared JSON wire contract for CLI stdin/stdout and HTTP.

use serde::{Deserialize, Serialize};

/// Default `limit` when omitted or zero in search requests.
pub const DEFAULT_SEARCH_LIMIT: usize = 30;

/// One document chunk to upsert during sync.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertItem {
    pub id: String,
    pub hash: String,
    pub text: String,
}

/// Sync request (CLI `magpie sync` / `POST /sync`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncRequest {
    pub namespace: String,
    /// Accepted for caller batching; Magpie never wipes unmentioned IDs.
    #[serde(default)]
    pub full: bool,
    #[serde(default)]
    pub upsert: Vec<UpsertItem>,
    #[serde(default)]
    pub delete_ids: Vec<String>,
}

/// Sync response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncResponse {
    pub synced: usize,
    pub deleted: usize,
}

/// Search request (CLI `magpie search` / `POST /search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchRequest {
    pub namespace: String,
    pub query: String,
    /// When omitted or `0`, defaults to [`DEFAULT_SEARCH_LIMIT`].
    #[serde(default)]
    pub limit: Option<usize>,
    /// When `None`, search the whole namespace.
    /// When `Some([])`, return no results.
    /// When `Some([...])`, restrict to those IDs.
    #[serde(default)]
    pub candidate_ids: Option<Vec<String>>,
}

impl SearchRequest {
    /// Effective result limit.
    pub fn effective_limit(&self) -> usize {
        match self.limit {
            None | Some(0) => DEFAULT_SEARCH_LIMIT,
            Some(n) => n,
        }
    }
}

/// One search hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchItem {
    pub id: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
}

/// Search response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub items: Vec<SearchItem>,
}

/// Health / readiness payload for `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub model: String,
    /// Whether model weights are currently loaded (`false` after idle unload).
    pub ready: bool,
}

/// OpenAI-compatible embeddings input: a single string or an array of strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Text(String),
    Texts(Vec<String>),
}

impl EmbeddingInput {
    /// Flatten to a non-empty list of texts. Empty arrays are invalid.
    pub fn into_texts(self) -> Result<Vec<String>, &'static str> {
        match self {
            Self::Text(s) => Ok(vec![s]),
            Self::Texts(v) if v.is_empty() => Err("input must not be an empty array"),
            Self::Texts(v) => Ok(v),
        }
    }
}

/// How `/v1/embeddings` should prepare input text before embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingInputType {
    /// Apply the active model's query prompt (same path as `/search`).
    Query,
    /// Apply the active model's document prompt (same path as `/sync`).
    Document,
    /// Embed verbatim with no auto-prompting (OpenAI-compatible default).
    Raw,
}

/// OpenAI-compatible `POST /v1/embeddings` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingsRequest {
    /// When omitted or `null`, Magpie embeds with the model it is serving.
    /// When set, must exactly match the served canonical id (including `:dim`).
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    /// Only `"float"` (or omitted) is supported.
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// `"query"` / `"document"` apply model prompts; omit/`null` for verbatim.
    #[serde(default)]
    pub input_type: Option<String>,
}

/// One embedding row in an OpenAI-compatible response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

/// OpenAI-compatible `POST /v1/embeddings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<EmbeddingData>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_defaults() {
        let req: SyncRequest = serde_json::from_str(r#"{"namespace":"/tmp/ns"}"#).unwrap();
        assert!(!req.full);
        assert!(req.upsert.is_empty());
        assert!(req.delete_ids.is_empty());
    }

    #[test]
    fn search_limit_defaults() {
        let req: SearchRequest =
            serde_json::from_str(r#"{"namespace":"/ns","query":"hi"}"#).unwrap();
        assert_eq!(req.effective_limit(), DEFAULT_SEARCH_LIMIT);
        let req0: SearchRequest =
            serde_json::from_str(r#"{"namespace":"/ns","query":"hi","limit":0}"#).unwrap();
        assert_eq!(req0.effective_limit(), DEFAULT_SEARCH_LIMIT);
    }

    #[test]
    fn candidate_ids_null_vs_empty() {
        let whole: SearchRequest =
            serde_json::from_str(r#"{"namespace":"/ns","query":"q"}"#).unwrap();
        assert!(whole.candidate_ids.is_none());
        let empty: SearchRequest =
            serde_json::from_str(r#"{"namespace":"/ns","query":"q","candidate_ids":[]}"#).unwrap();
        assert_eq!(empty.candidate_ids.as_deref(), Some(&[][..]));
    }

    #[test]
    fn embeddings_input_string_or_array() {
        let one: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":"hello"}"#).unwrap();
        assert_eq!(one.model.as_deref(), Some("m"));
        assert_eq!(one.input.into_texts().unwrap(), vec!["hello"]);

        let many: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":["a","b"]}"#).unwrap();
        assert_eq!(many.input.into_texts().unwrap(), vec!["a", "b"]);

        let empty: EmbeddingsRequest = serde_json::from_str(r#"{"model":"m","input":[]}"#).unwrap();
        assert!(empty.input.into_texts().is_err());
    }

    #[test]
    fn embeddings_model_and_input_type_optional() {
        let omit: EmbeddingsRequest = serde_json::from_str(r#"{"input":"hi"}"#).unwrap();
        assert!(omit.model.is_none());
        assert!(omit.input_type.is_none());

        let nulls: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":null,"input":"hi","input_type":null}"#).unwrap();
        assert!(nulls.model.is_none());
        assert!(nulls.input_type.is_none());

        let typed: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":"hi","input_type":"query"}"#).unwrap();
        assert_eq!(typed.input_type.as_deref(), Some("query"));
    }
}
