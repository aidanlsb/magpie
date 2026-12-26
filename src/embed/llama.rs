//! llama.cpp embedder: runs GGUF models through `llama-cpp-2`.

use std::borrow::Cow;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use hf_hub::api::sync::ApiBuilder;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use self_cell::self_cell;
use unicode_normalization::UnicodeNormalization;

use super::registry::{PromptStyle, ResolvedModel};
use super::{l2_normalize, Embedder};
use crate::config::{DevicePref, EmbedParams};

/// Tokens per llama.cpp call, shared by all texts in the call. This also bounds how
/// long other requests wait for their turn. Raised to
/// `max_length` when that is larger, because a text cannot span two calls.
const BATCH_TOKENS: usize = 2048;
/// Most texts per llama.cpp call.
const BATCH_TEXTS: usize = 16;

self_cell!(
    /// A context borrows its model, so the two are stored and dropped together.
    struct Session {
        owner: LlamaModel,
        #[not_covariant]
        dependent: LlamaContext,
    }
);

/// Production embedder for one resolved model.
pub struct LlamaEmbedder {
    session: Session,
    prompt: PromptStyle,
    /// Output length, after any Matryoshka truncation.
    dim: usize,
    max_length: usize,
}

impl LlamaEmbedder {
    pub fn load(params: &EmbedParams) -> Result<Self> {
        let path = fetch_gguf(&params.model, &params.cache_dir)?;
        let backend = backend();
        let cpu_only = params.device == DevicePref::Cpu;

        let mut model_params = LlamaModelParams::default();
        if cpu_only {
            model_params = model_params.with_n_gpu_layers(0);
        }
        let model = LlamaModel::load_from_file(backend, &path, &model_params)
            .with_context(|| format!("load {}", path.display()))?;

        let full_dim = model.n_embd_out() as usize;
        if let Some(dim) = params.dim.filter(|d| *d > full_dim) {
            bail!(
                "dim {dim} is larger than the {full_dim} dimensions of {}",
                params.model.repo_id
            );
        }

        let batch_tokens = BATCH_TOKENS.max(params.max_length) as u32;
        let threads = std::thread::available_parallelism()?.get() as i32;
        let context_params = LlamaContextParams::default()
            .with_embeddings(true)
            .with_n_ctx(NonZeroU32::new(batch_tokens))
            .with_n_batch(batch_tokens)
            .with_n_ubatch(batch_tokens)
            .with_n_seq_max(BATCH_TEXTS as u32)
            .with_kv_unified(true)
            .with_n_threads(threads)
            .with_n_threads_batch(threads)
            .with_offload_kqv(!cpu_only)
            .with_op_offload(!cpu_only);
        let session = Session::try_new(model, |model| model.new_context(backend, context_params))
            .context("create llama.cpp context")?;

        Ok(Self {
            session,
            prompt: params.model.prompt,
            dim: params.dim.unwrap_or(full_dim),
            max_length: params.max_length,
        })
    }
}

impl Embedder for LlamaEmbedder {
    fn dimensions(&self) -> usize {
        self.dim
    }

    fn embed_next(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (prompt, dim, max_length) = (self.prompt, self.dim, self.max_length);
        self.session.with_dependent_mut(|model, context| {
            let max_tokens = context.n_batch() as usize;
            let mut batch = LlamaBatch::new(max_tokens, 1);
            let (mut count, mut used) = (0, 0);
            for text in texts.iter().take(BATCH_TEXTS) {
                let tokens = tokenize(model, &normalize_text(prompt, text), max_length)?;
                used += tokens.len();
                if count > 0 && used > max_tokens {
                    break;
                }
                batch.add_sequence(&tokens, count, true)?;
                count += 1;
            }
            context.clear_kv_cache();
            context.decode(&mut batch).context("llama.cpp inference")?;
            (0..count)
                .map(|seq| {
                    let mut vector = context.embeddings_seq_ith(seq)?.to_vec();
                    vector.truncate(dim);
                    l2_normalize(&mut vector);
                    Ok(vector)
                })
                .collect()
        })
    }
}

/// llama.cpp's process-wide state. It can only be initialized once.
fn backend() -> &'static LlamaBackend {
    static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
    BACKEND.get_or_init(|| {
        // Route llama.cpp / ggml C++ logs into tracing before any backend or
        // Metal init, so they do not flood stderr. Magpie's default EnvFilter
        // keeps `llama-cpp-2` at error; raise it with RUST_LOG when debugging.
        llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
        LlamaBackend::init().expect("only initialized here")
    })
}

/// Qwen3's own tokenizer composes accents (`e` + `´` to `é`) first. llama.cpp's does not.
fn normalize_text(prompt: PromptStyle, text: &str) -> Cow<'_, str> {
    match prompt {
        PromptStyle::Qwen3 => Cow::Owned(text.nfc().collect()),
        _ => Cow::Borrowed(text),
    }
}

fn tokenize(model: &LlamaModel, text: &str, max_length: usize) -> Result<Vec<LlamaToken>> {
    let vocab = model.vocab();
    let tokens = vocab.tokenize(text.as_bytes(), true, true);
    if tokens.is_empty() {
        bail!("text has no tokens");
    }
    if tokens.len() <= max_length {
        return Ok(tokens);
    }
    // What the model wraps around every text, such as [CLS] and [SEP].
    let wrapper = vocab.tokenize(b"", true, true);
    Ok(truncate(tokens, &wrapper, max_length))
}

/// Cut `tokens` to `max_length`, keeping the closing special token if there is one.
fn truncate<T: Copy + PartialEq>(mut tokens: Vec<T>, wrapper: &[T], max_length: usize) -> Vec<T> {
    let opens = wrapper.first() == tokens.first();
    let closing = tokens
        .last()
        .copied()
        .filter(|last| wrapper.last() == Some(last) && (!opens || wrapper.len() > 1));
    tokens.truncate(max_length);
    if let (Some(closing), Some(last)) = (closing, tokens.last_mut()) {
        *last = closing;
    }
    tokens
}

/// Path to the model's GGUF file, downloading it on first use.
fn fetch_gguf(model: &ResolvedModel, cache_dir: &Path) -> Result<PathBuf> {
    let repo = ApiBuilder::new()
        .with_cache_dir(cache_dir.to_path_buf())
        .build()
        .context("create Hugging Face client")?
        .model(model.gguf_repo.clone());
    let file = match &model.gguf_file {
        Some(file) => file.clone(),
        None => match cached_gguf(cache_dir, &model.gguf_repo) {
            Some(path) => return Ok(path),
            None => {
                let info = repo
                    .info()
                    .with_context(|| format!("list files in {}", model.gguf_repo))?;
                let files: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
                pick_gguf(&files)
                    .with_context(|| {
                        format!(
                            "{} has no GGUF file; use a repo with GGUF weights",
                            model.gguf_repo
                        )
                    })?
                    .to_string()
            }
        },
    };
    repo.get(&file)
        .with_context(|| format!("download {file} from {}", model.gguf_repo))
}

/// A custom repo's file from an earlier run, so that later runs work offline.
fn cached_gguf(cache_dir: &Path, repo: &str) -> Option<PathBuf> {
    let snapshots = cache_dir
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .flatten()
        .filter_map(|snapshot| std::fs::read_dir(snapshot.path()).ok())
        .flat_map(|files| files.flatten().map(|file| file.path()))
        .find(|path| path.extension().is_some_and(|ext| ext == "gguf") && path.exists())
}

/// Prefer the 8-bit text model, then any other. `mmproj` files hold image and audio encoders.
fn pick_gguf(files: &[String]) -> Option<&str> {
    let mut models = files
        .iter()
        .map(String::as_str)
        .filter(|f| f.ends_with(".gguf") && !f.contains("mmproj"));
    models
        .clone()
        .find(|f| f.to_ascii_lowercase().contains("q8_0"))
        .or_else(|| models.next())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_qwen3_text_is_composed() {
        assert_eq!(
            normalize_text(PromptStyle::Qwen3, "cafe\u{301}"),
            "caf\u{e9}"
        );
        assert_eq!(
            normalize_text(PromptStyle::None, "cafe\u{301}"),
            "cafe\u{301}"
        );
    }

    #[test]
    fn truncate_keeps_the_closing_token() {
        // [CLS]=1 and [SEP]=2, as in BERT.
        assert_eq!(truncate(vec![1, 7, 8, 9, 2], &[1, 2], 3), vec![1, 7, 2]);
        // Only a closing token, as in Qwen3.
        assert_eq!(truncate(vec![7, 8, 9, 2], &[2], 3), vec![7, 8, 2]);
        // Only an opening token.
        assert_eq!(truncate(vec![1, 7, 8, 9], &[1], 3), vec![1, 7, 8]);
    }

    #[test]
    fn pick_gguf_prefers_the_8_bit_text_model() {
        let files = [
            "README.md",
            "mmproj-m-Q8_0.gguf",
            "m-BF16.gguf",
            "m-Q8_0.gguf",
        ]
        .map(String::from);
        assert_eq!(pick_gguf(&files), Some("m-Q8_0.gguf"));
        assert_eq!(pick_gguf(&files[..3]), Some("m-BF16.gguf"));
        assert_eq!(pick_gguf(&files[..2]), None);
    }
}
