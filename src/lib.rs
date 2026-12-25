//! Magpie: local semantic search and embedding CLI / HTTP server.

pub mod cli;
pub mod config;
pub mod embed;
pub mod ops;
pub mod protocol;
pub mod server;
pub mod store;

pub use config::{
    parse_idle_unload, Config, DevicePref, EmbedParams, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD,
    DEFAULT_MODEL,
};
pub use embed::{
    create_embedder, embed_in_batches, known_aliases, lazy_embedder, resolve_model, BackendKind,
    CandleEmbedder, Embedder, LazyEmbedder, MockEmbedder, PromptStyle, ResolvedModel,
    EMBED_SUB_BATCH_SIZE,
};
pub use ops::{run_embeddings, run_search, run_sync};
pub use protocol::{
    EmbeddingData, EmbeddingInput, EmbeddingInputType, EmbeddingsRequest, EmbeddingsResponse,
    SearchItem, SearchRequest, SearchResponse, SyncRequest, SyncResponse, UpsertItem,
    DEFAULT_SEARCH_LIMIT,
};
pub use store::VectorStore;
