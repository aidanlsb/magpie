//! Magpie: local semantic search and embedding CLI / HTTP server.

pub mod cli;
pub mod config;
pub mod embed;
pub mod ops;
pub mod protocol;
pub mod server;
pub mod store;

pub use config::{Config, DevicePref, EmbedParams, DEFAULT_ADDR, DEFAULT_MODEL};
pub use embed::{
    create_embedder, known_aliases, lazy_embedder, resolve_model, BackendKind, CandleEmbedder,
    Embedder, LazyEmbedder, MockEmbedder, PromptStyle, ResolvedModel,
};
pub use ops::{run_search, run_sync};
pub use protocol::{
    SearchItem, SearchRequest, SearchResponse, SyncRequest, SyncResponse, UpsertItem,
    DEFAULT_SEARCH_LIMIT,
};
pub use store::VectorStore;
