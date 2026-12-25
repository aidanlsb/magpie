//! Runtime configuration: paths, model, bind address.

use std::env;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};

/// Default HTTP bind address for `magpie serve`.
pub const DEFAULT_ADDR: &str = "127.0.0.1:8182";

/// Default Hugging Face repo for EmbeddingGemma 2 (270M text tower).
pub const DEFAULT_MODEL: &str = "google/embeddinggemma-2";

/// Full Matryoshka dimension for EmbeddingGemma 2.
pub const DEFAULT_DIM: usize = 768;

/// Token truncation length. 2048 is gentle on 8 GB Apple Silicon machines while
/// still covering long chunks; the model supports up to 8192.
pub const DEFAULT_MAX_LENGTH: usize = 2048;

/// Minimum / maximum Matryoshka output dimensions.
pub const DIM_MIN: usize = 128;
pub const DIM_MAX: usize = 768;

/// Maximum supported context window.
pub const MAX_LENGTH_LIMIT: usize = 8192;

/// Preferred inference device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePref {
    /// Metal + BF16 on macOS when available; otherwise CPU + F32.
    #[default]
    Auto,
    /// Force CPU + F32.
    Cpu,
}

impl DevicePref {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            other => bail!("unknown device '{other}' (expected auto|cpu)"),
        }
    }
}

/// Resolved Magpie configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Hugging Face repo id (e.g. `google/embeddinggemma-2`).
    pub model: String,
    /// Identifier stored in SQLite: `repo` or `repo:dim` when truncated.
    pub model_id: String,
    pub dim: usize,
    pub max_length: usize,
    pub device: DevicePref,
    pub cache_dir: PathBuf,
    pub db_path: PathBuf,
    pub addr: String,
}

impl Config {
    /// Build config from CLI overrides and environment variables.
    pub fn resolve(
        model: Option<&str>,
        dim: Option<usize>,
        max_length: Option<usize>,
        device: Option<&str>,
        cache_dir: Option<PathBuf>,
        db_path: Option<PathBuf>,
        addr: Option<&str>,
    ) -> Result<Self> {
        let model = model
            .map(str::to_string)
            .or_else(|| env::var("MAGPIE_MODEL").ok())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        if model.trim().is_empty() {
            bail!("model must not be empty");
        }

        let dim = dim
            .or_else(|| env::var("MAGPIE_DIM").ok().and_then(|s| s.parse().ok()))
            .unwrap_or(DEFAULT_DIM);
        if !(DIM_MIN..=DIM_MAX).contains(&dim) {
            bail!("dim must be in {DIM_MIN}..={DIM_MAX}, got {dim}");
        }

        let max_length = max_length
            .or_else(|| {
                env::var("MAGPIE_MAX_LENGTH")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(DEFAULT_MAX_LENGTH);
        if !(1..=MAX_LENGTH_LIMIT).contains(&max_length) {
            bail!("max-length must be in 1..={MAX_LENGTH_LIMIT}, got {max_length}");
        }

        let device = match device {
            Some(s) => DevicePref::parse(s)?,
            None => match env::var("MAGPIE_DEVICE") {
                Ok(s) => DevicePref::parse(&s)?,
                Err(_) => DevicePref::Auto,
            },
        };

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

        let model_id = storage_model_id(&model, dim);
        Ok(Self {
            model,
            model_id,
            dim,
            max_length,
            device,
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

/// SQLite model identifier: include `:dim` when Matryoshka-truncated so a dim
/// change forces clean re-embedding.
pub fn storage_model_id(repo: &str, dim: usize) -> String {
    if dim == DEFAULT_DIM {
        repo.to_string()
    } else {
        format!("{repo}:{dim}")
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
    fn default_model_resolves() {
        let cfg = Config::resolve(None, None, None, None, None, None, None).unwrap();
        assert_eq!(cfg.model, DEFAULT_MODEL);
        assert_eq!(cfg.model_id, DEFAULT_MODEL);
        assert_eq!(cfg.dim, DEFAULT_DIM);
        assert_eq!(cfg.max_length, DEFAULT_MAX_LENGTH);
        assert_eq!(cfg.device, DevicePref::Auto);
        assert_eq!(cfg.addr, DEFAULT_ADDR);
    }

    #[test]
    fn truncated_dim_enters_model_id() {
        let cfg = Config::resolve(
            Some("google/embeddinggemma-2"),
            Some(256),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cfg.model_id, "google/embeddinggemma-2:256");
    }

    #[test]
    fn rejects_invalid_dim() {
        let err = Config::resolve(None, Some(64), None, None, None, None, None).unwrap_err();
        assert!(err.to_string().contains("dim must be"));
    }

    #[test]
    fn rejects_invalid_max_length() {
        let err = Config::resolve(None, None, Some(0), None, None, None, None).unwrap_err();
        assert!(err.to_string().contains("max-length"));
    }

    #[test]
    fn device_cpu_parses() {
        let cfg = Config::resolve(None, None, None, Some("cpu"), None, None, None).unwrap();
        assert_eq!(cfg.device, DevicePref::Cpu);
    }

    #[test]
    fn unknown_device_errors() {
        let err = Config::resolve(None, None, None, Some("cuda"), None, None, None).unwrap_err();
        assert!(err.to_string().contains("unknown device"));
    }
}
