//! Request validation and response building shared by CLI and HTTP.

use crate::protocol::{
    EmbeddingData, EmbeddingInput, EmbeddingInputType, EmbeddingVector, EmbeddingsRequest,
    EmbeddingsResponse, EncodingFormat,
};
use crate::worker::EmbedWorker;

/// Build the OpenAI-compatible response for `vectors`.
pub fn embeddings_response(
    model: &str,
    vectors: Vec<Vec<f32>>,
    format: EncodingFormat,
) -> EmbeddingsResponse {
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| EmbeddingData {
            object: "embedding".into(),
            index,
            embedding: EmbeddingVector::encode(vector, format),
        })
        .collect();
    EmbeddingsResponse {
        object: "list".into(),
        model: model.to_string(),
        data,
    }
}

/// Answer one request outside an async runtime (`magpie embed`).
pub fn embed_once(
    worker: &EmbedWorker,
    req: &EmbeddingsRequest,
) -> Result<EmbeddingsResponse, EmbedError> {
    let request = validate_embeddings_request(worker.model_id(), req)?;
    let vectors = worker.embed_blocking(&request)?;
    Ok(embeddings_response(
        worker.model_id(),
        vectors,
        request.encoding_format,
    ))
}

/// Validated embeddings payload ready for [`EmbedWorker::embed`].
#[derive(Debug)]
pub struct ValidatedEmbeddings {
    pub texts: Vec<String>,
    pub input_type: EmbeddingInputType,
    pub encoding_format: EncodingFormat,
    pub dimensions: Option<usize>,
}

/// Validate an embeddings request against the served canonical model id.
pub fn validate_embeddings_request(
    served_model: &str,
    req: &EmbeddingsRequest,
) -> Result<ValidatedEmbeddings, EmbedError> {
    if let Some(requested) = req.model.as_deref() {
        if requested != served_model {
            return Err(EmbedError::ModelNotFound {
                requested: requested.to_string(),
                served: served_model.to_string(),
            });
        }
    }
    let encoding_format = match req.encoding_format.as_deref() {
        None | Some("float") => EncodingFormat::Float,
        Some("base64") => EncodingFormat::Base64,
        Some(other) => {
            return Err(EmbedError::BadRequest(format!(
                "unsupported encoding_format '{other}' (expected 'float' or 'base64')"
            )));
        }
    };
    let input_type = match req.input_type.as_deref() {
        None => EmbeddingInputType::Raw,
        Some("query") => EmbeddingInputType::Query,
        Some("document") => EmbeddingInputType::Document,
        Some(other) => {
            return Err(EmbedError::BadRequest(format!(
                "unsupported input_type '{other}' (expected 'query', 'document', or omit)"
            )));
        }
    };
    let texts = match &req.input {
        EmbeddingInput::Text(s) => vec![s.clone()],
        EmbeddingInput::Texts(v) if v.is_empty() => {
            return Err(EmbedError::BadRequest(
                "input must not be an empty array".into(),
            ));
        }
        EmbeddingInput::Texts(v) => v.clone(),
    };
    Ok(ValidatedEmbeddings {
        texts,
        input_type,
        encoding_format,
        dimensions: req.dimensions,
    })
}

/// Why a request failed.
#[derive(Debug)]
pub enum EmbedError {
    BadRequest(String),
    ModelNotFound {
        requested: String,
        served: String,
    },
    /// Too many requests are waiting.
    Overloaded,
    /// The model failed to load or run.
    Internal(anyhow::Error),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(msg) => write!(f, "{msg}"),
            Self::ModelNotFound { requested, served } => {
                write!(f, "model '{requested}' not found (serving '{served}')")
            }
            Self::Overloaded => write!(f, "too many requests are waiting; try again later"),
            Self::Internal(err) => write!(f, "{err:#}"),
        }
    }
}

impl std::error::Error for EmbedError {}

impl From<anyhow::Error> for EmbedError {
    fn from(err: anyhow::Error) -> Self {
        Self::Internal(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_omitted_model_and_raw_input_type() {
        let req = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("hi".into()),
            encoding_format: None,
            input_type: None,
            dimensions: None,
            user: None,
        };
        let v = validate_embeddings_request("served", &req).unwrap();
        assert_eq!(v.texts, vec!["hi"]);
        assert_eq!(v.input_type, EmbeddingInputType::Raw);
    }

    #[test]
    fn validate_model_mismatch() {
        let req = EmbeddingsRequest {
            model: Some("other".into()),
            input: EmbeddingInput::Text("hi".into()),
            encoding_format: None,
            input_type: None,
            dimensions: None,
            user: None,
        };
        let err = validate_embeddings_request("served", &req).unwrap_err();
        assert!(matches!(err, EmbedError::ModelNotFound { .. }));
    }

    #[test]
    fn validate_input_types() {
        for (value, expected) in [
            ("query", EmbeddingInputType::Query),
            ("document", EmbeddingInputType::Document),
        ] {
            let req = EmbeddingsRequest {
                model: None,
                input: EmbeddingInput::Texts(vec!["a".into()]),
                encoding_format: Some("float".into()),
                input_type: Some(value.into()),
                dimensions: None,
                user: None,
            };
            let v = validate_embeddings_request("m", &req).unwrap();
            assert_eq!(v.input_type, expected);
        }
        let bad = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("x".into()),
            encoding_format: None,
            input_type: Some("passage".into()),
            dimensions: None,
            user: None,
        };
        assert!(matches!(
            validate_embeddings_request("m", &bad).unwrap_err(),
            EmbedError::BadRequest(_)
        ));
    }
}
