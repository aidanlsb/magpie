//! Model registry: aliases, HF repo ids, and GGUF files.

use anyhow::{bail, Result};

use crate::protocol::EmbeddingInputType;

/// How to prepare query / document text before embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    /// EmbeddingGemma 2 named prompts (`Document` / `SearchQuery`).
    EmbeddingGemma2,
    /// Nomic `search_document:` / `search_query:` prefixes.
    Nomic,
    /// Qwen3 instruct prefix on queries; documents unchanged.
    Qwen3,
    /// No wrapping (BERT).
    None,
}

impl PromptStyle {
    /// Prepare `text` for embedding as `input_type`.
    pub fn apply(self, input_type: EmbeddingInputType, text: &str) -> String {
        match input_type {
            EmbeddingInputType::Raw => text.to_string(),
            EmbeddingInputType::Document => self.prefix_document(text),
            EmbeddingInputType::Query => self.prefix_query(text),
        }
    }

    pub fn prefix_document(self, text: &str) -> String {
        match self {
            Self::EmbeddingGemma2 => format!("title: none | text: {text}"),
            Self::Qwen3 | Self::None => text.to_string(),
            Self::Nomic => format!("search_document: {text}"),
        }
    }

    pub fn prefix_query(self, text: &str) -> String {
        match self {
            Self::EmbeddingGemma2 => format!("task: search result | query: {text}"),
            Self::None => text.to_string(),
            Self::Nomic => format!("search_query: {text}"),
            Self::Qwen3 => format!(
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{text}"
            ),
        }
    }
}

/// Matryoshka / output-dim support for a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DimSupport {
    pub min: usize,
    pub max: usize,
    /// Canonical full dimension (omitted from the model id when used).
    pub full: usize,
}

/// A known Magpie model entry.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub alias: &'static str,
    pub repo_id: &'static str,
    /// Hugging Face repo and file holding the GGUF weights.
    pub gguf_repo: &'static str,
    pub gguf_file: &'static str,
    pub prompt: PromptStyle,
    pub default_max_length: usize,
    pub max_length_limit: usize,
    pub dim: Option<DimSupport>,
}

/// Resolved model selection ready for loading.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub alias: String,
    pub repo_id: String,
    /// Hugging Face repo holding the GGUF weights.
    pub gguf_repo: String,
    /// File in `gguf_repo`. `None` picks one, preferring 8-bit.
    pub gguf_file: Option<String>,
    pub prompt: PromptStyle,
    pub default_max_length: usize,
    pub max_length_limit: usize,
    pub dim: Option<DimSupport>,
}

impl ResolvedModel {
    /// Canonical model id (`repo` or `repo:dim` when truncated).
    pub fn storage_model_id(&self, dim: Option<usize>) -> String {
        match (dim, self.dim) {
            (Some(d), Some(support)) if d != support.full => {
                format!("{}:{d}", self.repo_id)
            }
            _ => self.repo_id.clone(),
        }
    }
}

/// Built-in models.
fn catalog() -> &'static [ModelSpec] {
    &[
        ModelSpec {
            alias: "embeddinggemma-2",
            repo_id: "google/embeddinggemma-2",
            gguf_repo: "ggml-org/embeddinggemma-2-GGUF",
            gguf_file: "embeddinggemma-2-Q8_0.gguf",
            prompt: PromptStyle::EmbeddingGemma2,
            default_max_length: 2048,
            max_length_limit: 8192,
            dim: Some(DimSupport {
                min: 128,
                max: 768,
                full: 768,
            }),
        },
        ModelSpec {
            alias: "nomic-v2-moe",
            repo_id: "nomic-ai/nomic-embed-text-v2-moe",
            gguf_repo: "nomic-ai/nomic-embed-text-v2-moe-GGUF",
            gguf_file: "nomic-embed-text-v2-moe.Q8_0.gguf",
            prompt: PromptStyle::Nomic,
            default_max_length: 512,
            max_length_limit: 512,
            dim: None,
        },
        ModelSpec {
            alias: "mxbai-embed-large",
            repo_id: "mixedbread-ai/mxbai-embed-large-v1",
            gguf_repo: "mixedbread-ai/mxbai-embed-large-v1",
            gguf_file: "gguf/mxbai-embed-large-v1-f16.gguf",
            prompt: PromptStyle::None,
            default_max_length: 512,
            max_length_limit: 512,
            dim: None,
        },
        ModelSpec {
            alias: "qwen3-embedding-0.6b",
            repo_id: "Qwen/Qwen3-Embedding-0.6B",
            gguf_repo: "Qwen/Qwen3-Embedding-0.6B-GGUF",
            gguf_file: "Qwen3-Embedding-0.6B-Q8_0.gguf",
            prompt: PromptStyle::Qwen3,
            default_max_length: 512,
            max_length_limit: 8192,
            dim: Some(DimSupport {
                min: 1,
                max: 1024,
                full: 1024,
            }),
        },
    ]
}

/// Resolve a user-supplied `--model` / `MAGPIE_MODEL` value (alias or HF repo id).
pub fn resolve_model(input: &str) -> Result<ResolvedModel> {
    let raw = input.trim();
    if raw.is_empty() {
        bail!("model must not be empty");
    }
    let lower = raw.to_ascii_lowercase();

    for spec in catalog() {
        if lower == spec.alias || lower == spec.repo_id.to_ascii_lowercase() {
            return Ok(spec_to_resolved(spec));
        }
    }

    // Heuristic routing for custom repos of a known family.
    if lower.contains("embeddinggemma-2") || lower.contains("embeddinggemma2") {
        return Ok(custom(
            raw,
            PromptStyle::EmbeddingGemma2,
            2048,
            8192,
            Some(DimSupport {
                min: 128,
                max: 768,
                full: 768,
            }),
        ));
    }
    if lower.contains("nomic-embed-text-v2") || lower.contains("nomic-v2-moe") {
        return Ok(custom(raw, PromptStyle::Nomic, 512, 512, None));
    }
    if lower.contains("mxbai-embed") {
        return Ok(custom(raw, PromptStyle::None, 512, 512, None));
    }
    if lower.contains("qwen3-embedding") || lower.contains("qwen3-vl-embedding") {
        return Ok(custom(
            raw,
            PromptStyle::Qwen3,
            512,
            8192,
            Some(DimSupport {
                min: 1,
                max: 4096,
                full: 4096,
            }),
        ));
    }

    bail!(
        "unknown model '{raw}'. Known aliases: {}.",
        known_aliases().join(", ")
    )
}

fn spec_to_resolved(spec: &ModelSpec) -> ResolvedModel {
    ResolvedModel {
        alias: spec.alias.to_string(),
        repo_id: spec.repo_id.to_string(),
        gguf_repo: spec.gguf_repo.to_string(),
        gguf_file: Some(spec.gguf_file.to_string()),
        prompt: spec.prompt,
        default_max_length: spec.default_max_length,
        max_length_limit: spec.max_length_limit,
        dim: spec.dim,
    }
}

fn custom(
    repo_id: &str,
    prompt: PromptStyle,
    default_max_length: usize,
    max_length_limit: usize,
    dim: Option<DimSupport>,
) -> ResolvedModel {
    ResolvedModel {
        alias: repo_id.to_string(),
        repo_id: repo_id.to_string(),
        gguf_repo: repo_id.to_string(),
        gguf_file: None,
        prompt,
        default_max_length,
        max_length_limit,
        dim,
    }
}

/// Short aliases listed for help / docs.
pub fn known_aliases() -> Vec<&'static str> {
    catalog().iter().map(|s| s.alias).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_default_alias_and_repo() {
        let a = resolve_model("embeddinggemma-2").unwrap();
        assert_eq!(a.repo_id, "google/embeddinggemma-2");
        assert_eq!(a.gguf_repo, "ggml-org/embeddinggemma-2-GGUF");

        let b = resolve_model("google/embeddinggemma-2").unwrap();
        assert_eq!(b.gguf_file, a.gguf_file);
        assert_eq!(a.storage_model_id(None), "google/embeddinggemma-2");
        assert_eq!(a.storage_model_id(Some(768)), "google/embeddinggemma-2");
        assert_eq!(a.storage_model_id(Some(256)), "google/embeddinggemma-2:256");
    }

    #[test]
    fn resolves_other_aliases() {
        for (input, prompt) in [
            ("nomic-v2-moe", PromptStyle::Nomic),
            ("mxbai-embed-large", PromptStyle::None),
            ("qwen3-embedding-0.6b", PromptStyle::Qwen3),
            ("Qwen/Qwen3-Embedding-0.6B", PromptStyle::Qwen3),
        ] {
            assert_eq!(resolve_model(input).unwrap().prompt, prompt);
        }
    }

    #[test]
    fn heuristic_routes_custom_repos() {
        let m = resolve_model("org/my-embeddinggemma-2-finetune").unwrap();
        assert_eq!(m.prompt, PromptStyle::EmbeddingGemma2);
        assert_eq!(m.gguf_repo, "org/my-embeddinggemma-2-finetune");
        assert_eq!(m.gguf_file, None);
        assert_eq!(m.repo_id, "org/my-embeddinggemma-2-finetune");
    }

    #[test]
    fn unknown_model_errors() {
        let err = resolve_model("totally-unknown-model").unwrap_err();
        assert!(err.to_string().contains("unknown model"));
    }

    #[test]
    fn gemma_prompts() {
        let prompt = PromptStyle::EmbeddingGemma2;
        assert_eq!(prompt.prefix_document("hi"), "title: none | text: hi");
        assert_eq!(prompt.prefix_query("hi"), "task: search result | query: hi");
    }

    #[test]
    fn nomic_and_qwen_prompts() {
        assert!(PromptStyle::Nomic
            .prefix_query("hi")
            .starts_with("search_query:"));
        assert!(PromptStyle::Qwen3.prefix_query("hi").contains("Query:hi"));
        assert_eq!(PromptStyle::Qwen3.prefix_document("doc"), "doc");
    }
}
