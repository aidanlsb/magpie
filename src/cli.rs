//! CLI entrypoints for Magpie subcommands.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::config::{Config, DEFAULT_ADDR, DEFAULT_DIM, DEFAULT_MAX_LENGTH, DEFAULT_MODEL};
use crate::embed::{Embedder, FastEmbedEmbedder};
use crate::ops::{run_search, run_sync};
use crate::protocol::{SearchRequest, SyncRequest};
use crate::server::{self, AppState};
use crate::store::VectorStore;

/// Magpie — local semantic search and embedding.
#[derive(Debug, Parser)]
#[command(name = "magpie", version, about, long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Download/initialize the embedding model into the cache (idempotent).
    Setup {
        /// Hugging Face repo id (default: google/embeddinggemma-2).
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        /// Matryoshka output dimension (128..=768).
        #[arg(long, env = "MAGPIE_DIM", default_value_t = DEFAULT_DIM)]
        dim: usize,
        /// Tokenizer truncation length (1..=8192; default 2048).
        #[arg(long, env = "MAGPIE_MAX_LENGTH", default_value_t = DEFAULT_MAX_LENGTH)]
        max_length: usize,
        /// Inference device: `auto` (Metal on macOS) or `cpu`.
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        /// Model cache directory.
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
    },
    /// Sync embeddings: JSON request on stdin, JSON response on stdout.
    Sync {
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        #[arg(long, env = "MAGPIE_DIM", default_value_t = DEFAULT_DIM)]
        dim: usize,
        #[arg(long, env = "MAGPIE_MAX_LENGTH", default_value_t = DEFAULT_MAX_LENGTH)]
        max_length: usize,
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        #[arg(long, env = "MAGPIE_DB")]
        db: Option<PathBuf>,
    },
    /// Semantic search: JSON request on stdin, JSON response on stdout.
    Search {
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        #[arg(long, env = "MAGPIE_DIM", default_value_t = DEFAULT_DIM)]
        dim: usize,
        #[arg(long, env = "MAGPIE_MAX_LENGTH", default_value_t = DEFAULT_MAX_LENGTH)]
        max_length: usize,
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        #[arg(long, env = "MAGPIE_DB")]
        db: Option<PathBuf>,
    },
    /// Run the warm local HTTP server.
    Serve {
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        #[arg(long, env = "MAGPIE_DIM", default_value_t = DEFAULT_DIM)]
        dim: usize,
        #[arg(long, env = "MAGPIE_MAX_LENGTH", default_value_t = DEFAULT_MAX_LENGTH)]
        max_length: usize,
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        #[arg(long, env = "MAGPIE_DB")]
        db: Option<PathBuf>,
        /// Bind address (host:port).
        #[arg(long, env = "MAGPIE_ADDR", default_value = DEFAULT_ADDR)]
        addr: String,
    },
    /// Print version information.
    Version,
}

/// Run the CLI.
pub fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Setup {
            model,
            dim,
            max_length,
            device,
            cache_dir,
        } => cmd_setup(&model, dim, max_length, &device, cache_dir),
        Commands::Sync {
            model,
            dim,
            max_length,
            device,
            cache_dir,
            db,
        } => cmd_sync(&model, dim, max_length, &device, cache_dir, db),
        Commands::Search {
            model,
            dim,
            max_length,
            device,
            cache_dir,
            db,
        } => cmd_search(&model, dim, max_length, &device, cache_dir, db),
        Commands::Serve {
            model,
            dim,
            max_length,
            device,
            cache_dir,
            db,
            addr,
        } => {
            let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
            rt.block_on(cmd_serve(
                &model, dim, max_length, &device, cache_dir, db, &addr,
            ))
        }
        Commands::Version => {
            println!("magpie {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
    }
}

fn load_embedder(cfg: &Config) -> Result<FastEmbedEmbedder> {
    FastEmbedEmbedder::new(
        &cfg.model,
        &cfg.cache_dir,
        cfg.dim,
        cfg.max_length,
        cfg.device,
    )
}

fn cmd_setup(
    model: &str,
    dim: usize,
    max_length: usize,
    device: &str,
    cache_dir: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        Some(dim),
        Some(max_length),
        Some(device),
        cache_dir,
        None,
        None,
    )?;
    cfg.ensure_dirs()?;
    eprintln!(
        "magpie setup: model={} dim={} max_length={} device={:?} cache={}",
        cfg.model_id,
        cfg.dim,
        cfg.max_length,
        cfg.device,
        cfg.cache_dir.display()
    );
    eprintln!("loading model (download on first use)…");
    let embedder = load_embedder(&cfg)?;
    let _ = embedder.embed_query("magpie setup probe")?;
    eprintln!("ok: model {} ready", embedder.model_id());
    Ok(())
}

fn cmd_sync(
    model: &str,
    dim: usize,
    max_length: usize,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        Some(dim),
        Some(max_length),
        Some(device),
        cache_dir,
        db,
        None,
    )?;
    cfg.ensure_dirs()?;
    let req: SyncRequest = read_json_stdin().context("parse sync request JSON")?;
    let embedder = load_embedder(&cfg)?;
    let store = VectorStore::open(&cfg.db_path)?;
    let resp = run_sync(&store, &embedder, &req)?;
    write_json_stdout(&resp)?;
    Ok(())
}

fn cmd_search(
    model: &str,
    dim: usize,
    max_length: usize,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        Some(dim),
        Some(max_length),
        Some(device),
        cache_dir,
        db,
        None,
    )?;
    cfg.ensure_dirs()?;
    let req: SearchRequest = read_json_stdin().context("parse search request JSON")?;
    let embedder = load_embedder(&cfg)?;
    let store = VectorStore::open(&cfg.db_path)?;
    let resp = run_search(&store, &embedder, &req)?;
    write_json_stdout(&resp)?;
    Ok(())
}

async fn cmd_serve(
    model: &str,
    dim: usize,
    max_length: usize,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
    addr: &str,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        Some(dim),
        Some(max_length),
        Some(device),
        cache_dir,
        db,
        Some(addr),
    )?;
    cfg.ensure_dirs()?;

    eprintln!(
        "magpie serve: model={} db={} addr={}",
        cfg.model_id,
        cfg.db_path.display(),
        cfg.addr
    );
    eprintln!("loading embedding model…");
    let embedder = load_embedder(&cfg)?;
    let model_id = embedder.model_id().to_string();
    let store = VectorStore::open(&cfg.db_path)?;

    let state = Arc::new(AppState {
        embedder: Arc::new(embedder),
        store: Mutex::new(store),
        model: model_id,
        ready: true,
    });

    let sock: SocketAddr = cfg
        .addr
        .parse()
        .with_context(|| format!("invalid bind address '{}'", cfg.addr))?;
    server::serve(sock, state).await
}

fn read_json_stdin<T: serde::de::DeserializeOwned>() -> Result<T> {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).context("read stdin")?;
    serde_json::from_str(&buf).context("decode JSON")
}

fn write_json_stdout<T: serde::Serialize>(value: &T) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value).context("encode JSON")?;
    out.write_all(b"\n").context("write newline")?;
    out.flush().context("flush stdout")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::MockEmbedder;
    use crate::protocol::{SearchRequest, SyncRequest};

    #[test]
    fn json_sync_search_pipeline() {
        let embedder = MockEmbedder::new("mock", 8);
        let store = VectorStore::open_in_memory().unwrap();
        let sync: SyncRequest = serde_json::from_str(
            r#"{
                "namespace": "/abs/path",
                "full": false,
                "upsert": [{"id": "doc1", "hash": "sha256:abc", "text": "hello embedding"}],
                "delete_ids": []
            }"#,
        )
        .unwrap();
        let sync_resp = run_sync(&store, &embedder, &sync).unwrap();
        let sync_out = serde_json::to_string(&sync_resp).unwrap();
        assert!(sync_out.contains("\"synced\":1"));

        let search: SearchRequest = serde_json::from_str(
            r#"{
                "namespace": "/abs/path",
                "query": "embedding",
                "limit": 30,
                "candidate_ids": ["doc1"]
            }"#,
        )
        .unwrap();
        let search_resp = run_search(&store, &embedder, &search).unwrap();
        assert_eq!(search_resp.items.len(), 1);
        assert_eq!(search_resp.items[0].id, "doc1");
    }
}
