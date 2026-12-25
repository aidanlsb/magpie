//! Shared JSON wire contract for CLI stdin/stdout and HTTP.

use serde::{Deserialize, Serialize};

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

/// How embeddings should prepare input text before embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingInputType {
    /// Apply the active model's query prompt.
    Query,
    /// Apply the active model's document prompt.
    Document,
    /// Embed verbatim with no auto-prompting (OpenAI-compatible default).
    Raw,
}

/// OpenAI-compatible embeddings request (`POST /v1/embeddings` / `magpie embed`).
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

/// OpenAI-compatible embeddings response.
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
