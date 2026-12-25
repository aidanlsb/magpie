//! Embeddings orchestration shared by CLI and HTTP.

use anyhow::Result;

use crate::embed::{embed_in_batches, Embedder, EMBED_SUB_BATCH_SIZE};
use crate::protocol::{EmbeddingData, EmbeddingInputType, EmbeddingsRequest, EmbeddingsResponse};

/// OpenAI-compatible embeddings in bounded sub-batches.
///
/// Stateless — caller must already have validated `model`, `encoding_format`,
/// and `input_type`.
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
            // One text at a time (query path is single-string).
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

/// Validated embeddings payload ready for [`run_embeddings`].
#[derive(Debug)]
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

/// Client-facing validation failure for embeddings requests.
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
    use crate::embed::{MockEmbedder, EMBED_SUB_BATCH_SIZE};
    use crate::protocol::EmbeddingInput;
    use std::sync::Mutex;

    struct RecordingEmbedder {
        model_id: String,
        dims: usize,
        calls: Mutex<Vec<&'static str>>,
        chunk_sizes: Mutex<Vec<usize>>,
    }

    impl RecordingEmbedder {
        fn new(model_id: &str) -> Self {
            Self {
                model_id: model_id.into(),
                dims: 4,
                calls: Mutex::new(Vec::new()),
                chunk_sizes: Mutex::new(Vec::new()),
            }
        }

        fn embed_one(&self, text: &str) -> Vec<f32> {
            MockEmbedder::new(&self.model_id, self.dims)
                .embed_raw(&[text])
                .unwrap()
                .pop()
                .unwrap()
        }
    }

    impl Embedder for RecordingEmbedder {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.calls.lock().unwrap().push("documents");
            self.chunk_sizes.lock().unwrap().push(texts.len());
            Ok(texts.iter().map(|t| self.embed_one(t)).collect())
        }

        fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
            self.calls.lock().unwrap().push("query");
            Ok(self.embed_one(text))
        }

        fn embed_raw(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.calls.lock().unwrap().push("raw");
            self.chunk_sizes.lock().unwrap().push(texts.len());
            Ok(texts.iter().map(|t| self.embed_one(t)).collect())
        }
    }

    #[test]
    fn validate_omitted_model_and_raw_input_type() {
        let req = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("hi".into()),
            encoding_format: None,
            input_type: None,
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
        };
        let err = validate_embeddings_request("served", &req).unwrap_err();
        assert!(matches!(
            err,
            EmbeddingsValidationError::ModelNotFound { .. }
        ));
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
            };
            let v = validate_embeddings_request("m", &req).unwrap();
            assert_eq!(v.input_type, expected);
        }
        let bad = EmbeddingsRequest {
            model: None,
            input: EmbeddingInput::Text("x".into()),
            encoding_format: None,
            input_type: Some("passage".into()),
        };
        assert!(matches!(
            validate_embeddings_request("m", &bad).unwrap_err(),
            EmbeddingsValidationError::BadRequest(_)
        ));
    }

    #[test]
    fn run_embeddings_routes_input_types() {
        let rec = RecordingEmbedder::new("mock");
        let raw = run_embeddings(&rec, &["a".into()], EmbeddingInputType::Raw).unwrap();
        assert_eq!(raw.model, "mock");
        assert_eq!(raw.data.len(), 1);
        assert_eq!(*rec.calls.lock().unwrap(), vec!["raw"]);

        let doc = run_embeddings(
            &rec,
            &["d1".into(), "d2".into()],
            EmbeddingInputType::Document,
        )
        .unwrap();
        assert_eq!(doc.data.len(), 2);
        assert!(rec.calls.lock().unwrap().contains(&"documents"));

        let query =
            run_embeddings(&rec, &["q1".into(), "q2".into()], EmbeddingInputType::Query).unwrap();
        assert_eq!(query.data.len(), 2);
        assert_eq!(query.data[0].index, 0);
        assert_eq!(query.data[1].index, 1);
    }

    #[test]
    fn run_embeddings_sub_batches() {
        let rec = RecordingEmbedder::new("mock");
        let n = EMBED_SUB_BATCH_SIZE + EMBED_SUB_BATCH_SIZE / 2;
        let texts: Vec<String> = (0..n).map(|i| format!("t{i}")).collect();
        let resp = run_embeddings(&rec, &texts, EmbeddingInputType::Raw).unwrap();
        assert_eq!(resp.data.len(), n);
        let sizes = rec.chunk_sizes.lock().unwrap().clone();
        assert!(sizes.len() >= 2);
        assert!(sizes.iter().all(|&s| s <= EMBED_SUB_BATCH_SIZE));
        assert_eq!(sizes.iter().sum::<usize>(), n);
    }
}
