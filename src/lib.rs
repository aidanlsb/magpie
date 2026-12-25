//! Magpie: local semantic search and embedding CLI / HTTP server.

pub mod cli;
pub mod config;
pub mod embed;
pub mod ops;
pub mod protocol;
pub mod server;
pub mod store;

pub use config::Config;
pub use embed::{Embedder, FastEmbedEmbedder, MockEmbedder};
pub use ops::{run_search, run_sync};
pub use protocol::{
    SearchItem, SearchRequest, SearchResponse, SyncRequest, SyncResponse, UpsertItem,
    DEFAULT_SEARCH_LIMIT,
};
pub use store::VectorStore;
