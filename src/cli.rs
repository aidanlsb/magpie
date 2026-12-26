//! CLI entrypoints for Magpie subcommands.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::config::{parse_idle_unload, Config, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD, DEFAULT_MODEL};
use crate::embed::{lazy_embedder, Embedder, LazyEmbedder};
use crate::ops::{run_embeddings, validate_embeddings_request, EmbeddingsValidationError};
use crate::protocol::EmbeddingsRequest;
use crate::server::{self, AppState};

/// Magpie — stateless Unix-style local embedding CLI and HTTP server.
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
    /// Embed texts: JSON request on stdin, JSON response on stdout (same shape as `POST /v1/embeddings`).
    Embed {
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
    },
    /// Run the local HTTP embedding server (`GET /health`, `POST /v1/embeddings`).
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
        Commands::Embed {
            model,
            dim,
            max_length,
            device,
            cache_dir,
        } => cmd_embed(&model, dim, max_length, &device, cache_dir),
        Commands::Serve {
            model,
            dim,
            max_length,
            device,
            cache_dir,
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
    let cfg = Config::resolve(Some(model), dim, max_length, Some(device), cache_dir, None)?;
    cfg.ensure_dirs()?;
    eprintln!(
        "magpie setup: model={} dim={:?} max_length={} device={:?} cache={}",
        cfg.model_id,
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

fn cmd_embed(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::resolve(Some(model), dim, max_length, Some(device), cache_dir, None)?;
    cfg.ensure_dirs()?;
    let req: EmbeddingsRequest = read_json_stdin().context("parse embeddings request JSON")?;
    let validated = validate_embeddings_request(&cfg.model_id, &req).map_err(cli_validation_err)?;
    let embedder = lazy_embedder(cfg.embed_params());
    let resp = run_embeddings(&embedder, &validated)?;
    write_json_stdout(&resp)?;
    Ok(())
}

fn cli_validation_err(err: EmbeddingsValidationError) -> anyhow::Error {
    // Mirror HTTP semantics: model mismatch ~404, other validation ~400.
    anyhow::Error::msg(err.to_string())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    model: &str,
    dim: Option<usize>,
    max_length: Option<usize>,
    device: &str,
    cache_dir: Option<PathBuf>,
    addr: &str,
    idle_unload: &str,
) -> Result<()> {
    let cfg = Config::resolve(
        Some(model),
        dim,
        max_length,
        Some(device),
        cache_dir,
        Some(addr),
    )?;
    cfg.ensure_dirs()?;

    let idle = parse_idle_unload(idle_unload)?;
    let idle_enabled = !idle.is_zero();

    eprintln!(
        "magpie serve: model={} addr={} idle_unload={}",
        cfg.model_id,
        cfg.addr,
        if idle_enabled {
            idle_unload
        } else {
            "disabled"
        }
    );

    let embedder = LazyEmbedder::new(cfg.embed_params());
    if idle_enabled {
        eprintln!("model loads lazily on first /v1/embeddings request");
    } else {
        eprintln!("loading embedding model…");
        embedder.warm()?;
    }
    let model_id = embedder.model_id().to_string();

    let state = Arc::new(AppState {
        embedder: Arc::new(embedder),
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

/// One-shot embed path shared by CLI tests (same validation + response as `magpie embed`).
pub fn embed_once(
    served_model: &str,
    embedder: &dyn Embedder,
    req: &EmbeddingsRequest,
) -> Result<crate::protocol::EmbeddingsResponse> {
    let validated = validate_embeddings_request(served_model, req).map_err(cli_validation_err)?;
    run_embeddings(embedder, &validated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::MockEmbedder;
    use crate::protocol::{EmbeddingInput, EmbeddingVector};

    #[test]
    fn embed_cli_json_roundtrip() {
        let embedder = MockEmbedder::new("mock", 8);
        let req: EmbeddingsRequest = serde_json::from_str(
            r#"{
                "input": ["hello", "world"],
                "input_type": "document"
            }"#,
        )
        .unwrap();
        let resp = embed_once("mock", &embedder, &req).unwrap();
        let out = serde_json::to_string(&resp).unwrap();
        assert!(out.contains("\"object\":\"list\""));
        assert!(out.contains("\"model\":\"mock\""));
        assert_eq!(resp.data.len(), 2);
        assert_eq!(resp.data[0].index, 0);
        assert_eq!(resp.data[1].index, 1);
    }

    #[test]
    fn embed_cli_model_mismatch() {
        let embedder = MockEmbedder::new("mock", 8);
        let req = EmbeddingsRequest {
            model: Some("embeddinggemma-2".into()),
            input: EmbeddingInput::Text("hi".into()),
            encoding_format: None,
            input_type: None,
            dimensions: None,
            user: None,
        };
        let err = embed_once("mock", &embedder, &req).unwrap_err();
        assert!(err.to_string().contains("not found"));
    }

    #[test]
    fn embed_cli_input_type_query() {
        let embedder = MockEmbedder::new("mock", 8);
        let req = EmbeddingsRequest {
            model: Some("mock".into()),
            input: EmbeddingInput::Texts(vec!["q".into()]),
            encoding_format: Some("float".into()),
            input_type: Some("query".into()),
            dimensions: None,
            user: None,
        };
        let resp = embed_once("mock", &embedder, &req).unwrap();
        assert_eq!(resp.data.len(), 1);
        assert!(matches!(&resp.data[0].embedding, EmbeddingVector::Float(v) if v.len() == 8));
    }

    #[test]
    fn parse_idle_unload_default() {
        assert_eq!(
            parse_idle_unload(DEFAULT_IDLE_UNLOAD).unwrap(),
            std::time::Duration::from_secs(600)
        );
    }
}
