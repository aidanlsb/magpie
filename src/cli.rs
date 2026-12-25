//! CLI entrypoints for Magpie subcommands.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::config::{parse_idle_unload, Config, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD, DEFAULT_MODEL};
use crate::embed::{lazy_embedder, Embedder, LazyEmbedder};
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
        /// Model alias or Hugging Face repo id (default: google/embeddinggemma-2).
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        /// Matryoshka output dimension (model-dependent; e.g. 128..=768 for EmbeddingGemma 2).
        #[arg(long, env = "MAGPIE_DIM")]
        dim: Option<usize>,
        /// Tokenizer truncation length (model-dependent default; e.g. 2048 for EmbeddingGemma 2).
        #[arg(long, env = "MAGPIE_MAX_LENGTH")]
        max_length: Option<usize>,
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
        #[arg(long, env = "MAGPIE_DIM")]
        dim: Option<usize>,
        #[arg(long, env = "MAGPIE_MAX_LENGTH")]
        max_length: Option<usize>,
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
        #[arg(long, env = "MAGPIE_DIM")]
        dim: Option<usize>,
        #[arg(long, env = "MAGPIE_MAX_LENGTH")]
        max_length: Option<usize>,
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        #[arg(long, env = "MAGPIE_DB")]
        db: Option<PathBuf>,
    },
    /// Run the local HTTP server.
    Serve {
        #[arg(long, env = "MAGPIE_MODEL", default_value = DEFAULT_MODEL)]
        model: String,
        #[arg(long, env = "MAGPIE_DIM")]
        dim: Option<usize>,
        #[arg(long, env = "MAGPIE_MAX_LENGTH")]
        max_length: Option<usize>,
        #[arg(long, env = "MAGPIE_DEVICE", default_value = "auto")]
        device: String,
        #[arg(long, env = "MAGPIE_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        #[arg(long, env = "MAGPIE_DB")]
        db: Option<PathBuf>,
        /// Bind address (host:port).
        #[arg(long, env = "MAGPIE_ADDR", default_value = DEFAULT_ADDR)]
        addr: String,
        /// Unload model weights after this idle duration (`0` disables).
        /// Accepts human durations like `30s`, `10m`, `1h`. Default: `10m`.
        #[arg(long, env = "MAGPIE_IDLE_UNLOAD", default_value = DEFAULT_IDLE_UNLOAD)]
        idle_unload: String,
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
            idle_unload,
        } => {
            let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
            rt.block_on(cmd_serve(
                &model,
                dim,
                max_length,
                &device,
                cache_dir,
                db,
                &addr,
                &idle_unload,
            ))
        }
        Commands::Version => {
            println!("magpie {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
    }
}

fn cmd_setup(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        dim,
        max_length,
        Some(device),
        cache_dir,
        None,
        None,
    )?;
    cfg.ensure_dirs()?;
    eprintln!(
        "magpie setup: model={} backend={:?} dim={:?} max_length={} device={:?} cache={}",
        cfg.model_id,
        cfg.model.backend,
        cfg.dim,
        cfg.max_length,
        cfg.device,
        cfg.cache_dir.display()
    );
    eprintln!("loading model (download on first use)…");
    let embedder = lazy_embedder(cfg.embed_params());
    embedder.warm()?;
    let _ = embedder.embed_query("magpie setup probe")?;
    eprintln!("ok: model {} ready", embedder.model_id());
    Ok(())
}

fn cmd_sync(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        dim,
        max_length,
        Some(device),
        cache_dir,
        db,
        None,
    )?;
    cfg.ensure_dirs()?;
    let req: SyncRequest = read_json_stdin().context("parse sync request JSON")?;
    // Lazy: unchanged hashes / delete-only syncs never download weights.
    let embedder = lazy_embedder(cfg.embed_params());
    let store = VectorStore::open(&cfg.db_path)?;
    let resp = run_sync(&store, &embedder, &req)?;
    write_json_stdout(&resp)?;
    Ok(())
}

fn cmd_search(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        dim,
        max_length,
        Some(device),
        cache_dir,
        db,
        None,
    )?;
    cfg.ensure_dirs()?;
    let req: SearchRequest = read_json_stdin().context("parse search request JSON")?;
    // Lazy: empty candidate_ids returns immediately without loading.
    let embedder = lazy_embedder(cfg.embed_params());
    let store = VectorStore::open(&cfg.db_path)?;
    let resp = run_search(&store, &embedder, &req)?;
    write_json_stdout(&resp)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
    db: Option<PathBuf>,
    addr: &str,
    idle_unload: &str,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        dim,
        max_length,
        Some(device),
        cache_dir,
        db,
        Some(addr),
    )?;
    cfg.ensure_dirs()?;

    let idle = parse_idle_unload(idle_unload)?;
    let idle_enabled = !idle.is_zero();

    eprintln!(
        "magpie serve: model={} backend={:?} db={} addr={} idle_unload={}",
        cfg.model_id,
        cfg.model.backend,
        cfg.db_path.display(),
        cfg.addr,
        if idle_enabled {
            idle_unload
        } else {
            "disabled"
        }
    );

    let embedder = LazyEmbedder::new(cfg.embed_params());
    if idle_enabled {
        eprintln!("model loads lazily on first /v1/embeddings, /sync, or /search");
    } else {
        eprintln!("loading embedding model…");
        embedder.warm()?;
    }
    let model_id = embedder.model_id().to_string();
    // Store is opened for /sync and /search; /v1/embeddings never touches it.
    let store = VectorStore::open(&cfg.db_path)?;

    let state = Arc::new(AppState {
        embedder: Arc::new(embedder),
        store: Mutex::new(store),
        model: model_id,
    });

    let sock: SocketAddr = cfg
        .addr
        .parse()
        .with_context(|| format!("invalid bind address '{}'", cfg.addr))?;
    let idle_opt = if idle_enabled { Some(idle) } else { None };
    server::serve(sock, state, idle_opt).await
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
