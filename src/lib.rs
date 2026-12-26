//! Magpie: stateless local embedding CLI / HTTP server.

pub mod cli;
pub mod config;
pub mod embed;
pub mod ops;
pub mod protocol;
pub mod server;

pub use config::{
    parse_idle_unload, Config, DevicePref, EmbedParams, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD,
    DEFAULT_MODEL,
};
pub use embed::{
    create_embedder, embed_in_batches, known_aliases, lazy_embedder, resolve_model, Embedder,
    LazyEmbedder, LlamaEmbedder, MockEmbedder, PromptStyle, ResolvedModel, EMBED_SUB_BATCH_SIZE,
};
pub use ops::{
    run_embeddings, validate_embeddings_request, EmbeddingsValidationError, ValidatedEmbeddings,
};
pub use protocol::{
    EmbeddingData, EmbeddingInput, EmbeddingInputType, EmbeddingVector, EmbeddingsRequest,
    EmbeddingsResponse, EncodingFormat, ErrorDetail, ErrorResponse, HealthResponse,
};
