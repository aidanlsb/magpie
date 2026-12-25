//! Runtime configuration: paths, model, bind address.

use std::env;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use fastembed::EmbeddingModel;

/// Default HTTP bind address for `magpie serve`.
pub const DEFAULT_ADDR: &str = "127.0.0.1:8182";

/// Default embedding model (compact quantized Nomic v1.5).
pub const DEFAULT_MODEL: &str = "NomicEmbedTextV15Q";

/// Resolved Magpie configuration.
#[derive(Debug, Clone)]
pub struct Config {
    pub model: EmbeddingModel,
    pub model_id: String,
    pub cache_dir: PathBuf,
    pub db_path: PathBuf,
    pub addr: String,
}

impl Config {
    /// Build config from CLI overrides and environment variables.
    pub fn resolve(
        model: Option<&str>,
        cache_dir: Option<PathBuf>,
        db_path: Option<PathBuf>,
        addr: Option<&str>,
    ) -> Result<Self> {
        let model_id = model
            .map(str::to_string)
            .or_else(|| env::var("MAGPIE_MODEL").ok())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());

        let model: EmbeddingModel = model_id
            .parse()
            .map_err(|e: String| anyhow::anyhow!("{e}"))
            .with_context(|| format!("unknown embedding model '{model_id}'"))?;

        let cache_dir = cache_dir
            .or_else(|| env::var_os("MAGPIE_CACHE_DIR").map(PathBuf::from))
            .unwrap_or_else(default_cache_dir);

        let db_path = db_path
            .or_else(|| env::var_os("MAGPIE_DB").map(PathBuf::from))
            .unwrap_or_else(|| default_data_dir().join("magpie.db"));

        let addr = addr
            .map(str::to_string)
            .or_else(|| env::var("MAGPIE_ADDR").ok())
            .unwrap_or_else(|| DEFAULT_ADDR.to_string());

        if addr.trim().is_empty() {
            bail!("bind address must not be empty");
        }

        let resolved_id = format!("{:?}", model);
        Ok(Self {
            model,
            model_id: resolved_id,
            cache_dir,
            db_path,
            addr,
        })
    }

    /// Ensure cache and data parent directories exist.
    pub fn ensure_dirs(&self) -> Result<()> {
        std::fs::create_dir_all(&self.cache_dir)
            .with_context(|| format!("create cache dir {}", self.cache_dir.display()))?;
        if let Some(parent) = self.db_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create db dir {}", parent.display()))?;
        }
        Ok(())
    }
}

fn default_cache_dir() -> PathBuf {
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("magpie");
    }
    home_dir()
        .map(|h| h.join(".cache").join("magpie"))
        .unwrap_or_else(|| PathBuf::from(".cache/magpie"))
}

fn default_data_dir() -> PathBuf {
    if let Some(xdg) = env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("magpie");
    }
    home_dir()
        .map(|h| h.join(".local").join("share").join("magpie"))
        .unwrap_or_else(|| PathBuf::from(".local/share/magpie"))
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_parses() {
        let cfg = Config::resolve(None, None, None, None).unwrap();
        assert_eq!(cfg.model_id, "NomicEmbedTextV15Q");
        assert_eq!(cfg.addr, DEFAULT_ADDR);
    }

    #[test]
    fn model_override_via_arg() {
        let cfg = Config::resolve(Some("AllMiniLML6V2"), None, None, None).unwrap();
        assert_eq!(cfg.model_id, "AllMiniLML6V2");
    }

    #[test]
    fn unknown_model_errors() {
        let err = Config::resolve(Some("NotARealModel"), None, None, None).unwrap_err();
        assert!(err.to_string().contains("unknown embedding model"));
    }
}
