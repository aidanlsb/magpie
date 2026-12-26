//! Shared JSON wire contract for CLI stdin/stdout and HTTP.

use base64::prelude::{Engine, BASE64_STANDARD};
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
#[serde(untagged, expecting = "input must be a string or an array of strings")]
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

/// How each vector is written in the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingFormat {
    Float,
    /// Little-endian `f32` bytes in base64. The OpenAI Python client's default.
    Base64,
}

/// OpenAI-compatible embeddings request (`POST /v1/embeddings` / `magpie embed`).
///
/// Unknown fields are errors, so that no option is silently ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingsRequest {
    /// When omitted or `null`, Magpie embeds with the model it is serving.
    /// When set, must exactly match the served canonical id (including `:dim`).
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    /// `"float"` (default) or `"base64"`.
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// `"query"` / `"document"` apply model prompts; omit/`null` for verbatim.
    #[serde(default)]
    pub input_type: Option<String>,
    /// When set, must equal the served vector size. `--dim` chooses that size.
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// OpenAI's end-user id. Accepted and ignored: it cannot affect the result.
    #[serde(default)]
    pub user: Option<String>,
}

/// One vector, in the requested [`EncodingFormat`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

impl EmbeddingVector {
    pub fn encode(vector: Vec<f32>, format: EncodingFormat) -> Self {
        match format {
            EncodingFormat::Float => Self::Float(vector),
            EncodingFormat::Base64 => {
                let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
                Self::Base64(BASE64_STANDARD.encode(bytes))
            }
        }
    }
}

/// One embedding row in an OpenAI-compatible response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: EmbeddingVector,
}

/// OpenAI-compatible error body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub param: Option<String>,
    pub code: Option<String>,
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
    fn unknown_fields_and_token_arrays_are_errors() {
        let parse = |json| serde_json::from_str::<EmbeddingsRequest>(json);
        assert!(parse(r#"{"input":"hi","user":"u1"}"#).is_ok());
        let err = parse(r#"{"input":"hi","dimension":256}"#).unwrap_err();
        assert!(err.to_string().contains("unknown field `dimension`"));
        let err = parse(r#"{"input":[1,2]}"#).unwrap_err();
        assert!(err.to_string().contains("array of strings"));
    }

    #[test]
    fn base64_is_little_endian_f32() {
        assert_eq!(
            EmbeddingVector::encode(vec![1.0, -2.0], EncodingFormat::Base64),
            EmbeddingVector::Base64("AACAPwAAAMA=".into())
        );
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
