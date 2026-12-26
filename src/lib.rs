//! Magpie: stateless local embedding CLI / HTTP server.

pub mod cli;
pub mod config;
pub mod embed;
pub mod ops;
pub mod protocol;
pub mod server;
pub mod worker;

pub use config::{
    parse_idle_unload, Config, DevicePref, EmbedParams, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD,
    DEFAULT_MODEL,
};
pub use embed::{
    known_aliases, resolve_model, Embedder, LlamaEmbedder, MockEmbedder, PromptStyle, ResolvedModel,
};
pub use ops::{
    embed_once, embeddings_response, validate_embeddings_request, EmbedError, ValidatedEmbeddings,
};
pub use protocol::{
    EmbeddingData, EmbeddingInput, EmbeddingInputType, EmbeddingVector, EmbeddingsRequest,
    EmbeddingsResponse, EncodingFormat, ErrorDetail, ErrorResponse, HealthResponse,
};
pub use worker::EmbedWorker;
