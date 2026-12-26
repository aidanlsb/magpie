//! CLI entrypoints for Magpie subcommands.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use crate::config::{parse_idle_unload, Config, DEFAULT_ADDR, DEFAULT_IDLE_UNLOAD, DEFAULT_MODEL};
use crate::ops::{embed_once, ValidatedEmbeddings};
use crate::protocol::{EmbeddingInputType, EmbeddingsRequest, EncodingFormat};
use crate::server;
use crate::worker::EmbedWorker;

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
    let worker = EmbedWorker::new(cfg.embed_params(), None);
    worker.embed_blocking(&ValidatedEmbeddings {
        texts: vec!["magpie setup probe".into()],
        input_type: EmbeddingInputType::Query,
        encoding_format: EncodingFormat::Float,
        dimensions: None,
    })?;
    eprintln!("ok: model {} ready", worker.model_id());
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
    let worker = EmbedWorker::new(cfg.embed_params(), None);
    let resp = embed_once(&worker, &req)?;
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

    let worker = EmbedWorker::new(cfg.embed_params(), idle_enabled.then_some(idle));
    if idle_enabled {
        eprintln!("model loads lazily on first /v1/embeddings request");
    } else {
        eprintln!("loading embedding model…");
        worker.warm().await?;
    }
    let sock: SocketAddr = cfg
        .addr
        .parse()
        .with_context(|| format!("invalid bind address '{}'", cfg.addr))?;
    server::serve(sock, Arc::new(worker)).await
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

    #[test]
    fn parse_idle_unload_default() {
        assert_eq!(
            parse_idle_unload(DEFAULT_IDLE_UNLOAD).unwrap(),
            std::time::Duration::from_secs(600)
        );
    }
}
