//! Runtime configuration: paths, model, bind address.

use std::env;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};

/// Default idle-unload duration for `magpie serve` (`10m`).
pub const DEFAULT_IDLE_UNLOAD: &str = "10m";

/// Parse a human duration like `30s`, `10m`, `1h`, or `0` (disabled).
///
/// Accepted units: `s` / `sec` / `secs` / `second` / `seconds`,
/// `m` / `min` / `mins` / `minute` / `minutes`,
/// `h` / `hr` / `hrs` / `hour` / `hours`. Bare `0` means disabled.
pub fn parse_idle_unload(s: &str) -> Result<Duration> {
    let raw = s.trim().to_ascii_lowercase();
    if raw.is_empty() {
        bail!("idle-unload duration must not be empty");
    }
    if raw == "0" {
        return Ok(Duration::ZERO);
    }

    let split = raw
        .char_indices()
        .find(|(_, c)| c.is_ascii_alphabetic())
        .map(|(i, _)| i)
        .unwrap_or(raw.len());
    let (num_str, unit) = raw.split_at(split);
    if num_str.is_empty() {
        bail!("idle-unload duration '{s}' missing number");
    }
    let n: u64 = num_str
        .parse()
        .with_context(|| format!("invalid idle-unload number in '{s}'"))?;
    if n == 0 {
        return Ok(Duration::ZERO);
    }

    let secs = match unit {
        "" | "s" | "sec" | "secs" | "second" | "seconds" => n,
        "m" | "min" | "mins" | "minute" | "minutes" => n.saturating_mul(60),
        "h" | "hr" | "hrs" | "hour" | "hours" => n.saturating_mul(3600),
        other => bail!("unknown idle-unload unit '{other}' in '{s}' (expected s, m, or h)"),
    };
    Ok(Duration::from_secs(secs))
}

use crate::embed::{resolve_model, validate_params, ResolvedModel};

/// Default HTTP bind address for `magpie serve`.
pub const DEFAULT_ADDR: &str = "127.0.0.1:8182";

/// Default Hugging Face repo / alias for EmbeddingGemma 2 (270M text tower).
pub const DEFAULT_MODEL: &str = "google/embeddinggemma-2";

/// Preferred inference device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePref {
    /// Metal on macOS when available (BF16 for EmbeddingGemma 2); otherwise CPU + F32.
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

/// Parameters needed to construct a production embedder.
#[derive(Debug, Clone)]
pub struct EmbedParams {
    pub model: ResolvedModel,
    pub model_id: String,
    pub dim: Option<usize>,
    pub max_length: usize,
    pub device: DevicePref,
    pub cache_dir: PathBuf,
}

/// Resolved Magpie configuration.
#[derive(Debug, Clone)]
pub struct Config {
    pub model: ResolvedModel,
    /// Identifier stored in SQLite: `repo` or `repo:dim` when truncated.
    pub model_id: String,
    pub dim: Option<usize>,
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
        let model_input = model
            .map(str::to_string)
            .or_else(|| env::var("MAGPIE_MODEL").ok())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());

        let resolved = resolve_model(&model_input)?;

        let dim = dim.or_else(|| env::var("MAGPIE_DIM").ok().and_then(|s| s.parse().ok()));

        let max_length = max_length
            .or_else(|| {
                env::var("MAGPIE_MAX_LENGTH")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(resolved.default_max_length);

        validate_params(&resolved, dim, max_length)?;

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

        let model_id = resolved.storage_model_id(dim);
        Ok(Self {
            model: resolved,
            model_id,
            dim,
            max_length,
            device,
            cache_dir,
            db_path,
            addr,
        })
    }

    /// Parameters for constructing / lazily loading the embedder.
    pub fn embed_params(&self) -> EmbedParams {
        EmbedParams {
            model: self.model.clone(),
            model_id: self.model_id.clone(),
            dim: self.dim,
            max_length: self.max_length,
            device: self.device,
            cache_dir: self.cache_dir.clone(),
        }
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
    use crate::embed::BackendKind;

    #[test]
    fn default_model_resolves() {
        let cfg = Config::resolve(None, None, None, None, None, None, None).unwrap();
        assert_eq!(cfg.model.repo_id, DEFAULT_MODEL);
        assert_eq!(cfg.model_id, DEFAULT_MODEL);
        assert_eq!(cfg.model.backend, BackendKind::EmbeddingGemma2);
        assert_eq!(cfg.dim, None);
        assert_eq!(cfg.max_length, 2048);
        assert_eq!(cfg.device, DevicePref::Auto);
        assert_eq!(cfg.addr, DEFAULT_ADDR);
    }

    #[test]
    fn alias_resolves() {
        let cfg =
            Config::resolve(Some("embeddinggemma-2"), None, None, None, None, None, None).unwrap();
        assert_eq!(cfg.model.repo_id, "google/embeddinggemma-2");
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
        assert_eq!(cfg.dim, Some(256));
    }

    #[test]
    fn rejects_invalid_dim_for_gemma() {
        let err = Config::resolve(None, Some(64), None, None, None, None, None).unwrap_err();
        assert!(err.to_string().contains("dim must be"));
    }

    #[test]
    fn rejects_dim_for_nomic() {
        let err = Config::resolve(
            Some("nomic-v2-moe"),
            Some(256),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("does not support --dim"));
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

    #[test]
    fn unknown_model_errors() {
        let err =
            Config::resolve(Some("NotARealModel"), None, None, None, None, None, None).unwrap_err();
        assert!(err.to_string().contains("unknown model"));
    }

    #[test]
    fn parse_idle_unload_durations() {
        assert_eq!(parse_idle_unload("0").unwrap(), Duration::ZERO);
        assert_eq!(parse_idle_unload("0s").unwrap(), Duration::ZERO);
        assert_eq!(parse_idle_unload("30s").unwrap(), Duration::from_secs(30));
        assert_eq!(parse_idle_unload("10m").unwrap(), Duration::from_secs(600));
        assert_eq!(parse_idle_unload("1h").unwrap(), Duration::from_secs(3600));
        assert_eq!(parse_idle_unload("90").unwrap(), Duration::from_secs(90));
        assert!(parse_idle_unload("10x").is_err());
        assert!(parse_idle_unload("").is_err());
    }
}
