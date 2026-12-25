# Magpie

Stateless local embeddings. One binary, no cloud, no Ollama: llama.cpp is built in and runs GGUF models (default: Google's EmbeddingGemma 2, 270M, at 8 bits). OpenAI-compatible `POST /v1/embeddings` over HTTP, plus a matching one-shot CLI. No vector database, no index — Magpie only embeds.

On Apple Silicon, inference runs on the GPU through Metal. Force CPU with `--device cpu`.

## Install

```bash
cargo install --path .
# or
cargo build --release
```

Requires Rust 1.88+, CMake, a C++ compiler and libclang. On macOS, `xcode-select --install` provides the last two and `brew install cmake` the first. The first build downloads and compiles llama.cpp.

## Quick start

```bash
# Download/cache EmbeddingGemma 2 (310 MB) under ~/.cache/magpie
magpie setup

# One-shot embed (stdin JSON → stdout JSON; same shape as POST /v1/embeddings)
echo '{"input": ["hello world", "another passage"]}' | magpie embed

# HTTP daemon
magpie serve
# Keep the model resident: magpie serve --idle-unload 0
```

`setup` warms the model eagerly. `embed` and `serve` load weights on first inference. `serve` unloads after `--idle-unload` (default `10m`) unless disabled with `0`.

## Commands

| Command | Role |
|---------|------|
| `magpie setup` | Download/initialize the model; verify it embeds |
| `magpie embed` | One-shot embeddings (JSON I/O, same as `POST /v1/embeddings`) |
| `magpie serve` | HTTP on `127.0.0.1:8182` |
| `magpie version` | Print version |

Flags / env (on subcommands): `--model` / `MAGPIE_MODEL`, `--dim` / `MAGPIE_DIM`, `--max-length` / `MAGPIE_MAX_LENGTH`, `--device` / `MAGPIE_DEVICE`, `--cache-dir` / `MAGPIE_CACHE_DIR`, `--addr` / `MAGPIE_ADDR`, `--idle-unload` / `MAGPIE_IDLE_UNLOAD` (serve only).

## Models

Pick by short alias or Hugging Face repo id (`--model` / `MAGPIE_MODEL`):

| Alias | Repo | Weights |
|-------|------|---------|
| `embeddinggemma-2` (default) | `google/embeddinggemma-2` | 8-bit, `ggml-org/embeddinggemma-2-GGUF` |
| `nomic-v2-moe` | `nomic-ai/nomic-embed-text-v2-moe` | 8-bit, `nomic-ai/nomic-embed-text-v2-moe-GGUF` |
| `mxbai-embed-large` | `mixedbread-ai/mxbai-embed-large-v1` | 16-bit, same repo |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | 8-bit, `Qwen/Qwen3-Embedding-0.6B-GGUF` |

A custom repo works if its name shows one of these families and it holds a GGUF file. Magpie picks the `Q8_0` file if there is one.

## HTTP

- `GET /health` → `{ "status": "ok", "model", "ready" }` (`ready` is whether weights are loaded; never triggers a load)
- `POST /v1/embeddings` — OpenAI-compatible embeddings

Blocking embedding runs on `spawn_blocking`; SIGINT/SIGTERM shut the server down cleanly. Large inputs are embedded in bounded sub-batches (32 texts) to limit peak memory.

### Embeddings example

```bash
# Serve EmbeddingGemma 2 truncated to 256 dims
magpie serve --dim 256

# Verbatim (OpenAI-compatible default): omit model / input_type
curl -s http://127.0.0.1:8182/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{
    "input": ["title: none | text: hello world", "another passage"]
  }'

# Optional: apply Magpie's document or query prompts
curl -s http://127.0.0.1:8182/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input": "search terms", "input_type": "query"}'
```

The CLI mirrors the same JSON:

```bash
echo '{"input": "search terms", "input_type": "query"}' | magpie embed
```

`model` is optional. When omitted or `null`, Magpie uses the model it is serving (CLI: the `--model` / `--dim` resolved id). When provided, it must exactly match the canonical served id (including the `:dim` suffix when `--dim` is set); short aliases like `embeddinggemma-2` return `404` (CLI: error). The response always reports the served canonical id.

`input_type` is optional:

| Value | Behavior |
|-------|----------|
| omitted / `null` | Embed **verbatim** (`embed_raw`) — no auto-prompts (strict OpenAI clients) |
| `"query"` | Apply the active model's query prompt |
| `"document"` | Apply the active model's document prompt |
| anything else | `400 Bad Request` |

Symmetric models without query/document prompts treat `"query"` / `"document"` as plain embeds (no artificial prefixes).

## JSON protocol

### Embeddings request → response

```json
{
  "model": "google/embeddinggemma-2:256",
  "input": ["text one", "text two"],
  "encoding_format": "float",
  "input_type": "document"
}
```

```json
{
  "object": "list",
  "model": "google/embeddinggemma-2:256",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.01, -0.02]}
  ]
}
```

`input` may be a string or an array of strings. `model` and `input_type` may be omitted. Unsupported `encoding_format` or `input_type` values return `400`. A provided `model` that does not match the served id returns `404`.

## Configuration

| Variable / flag | Default |
|-----------------|---------|
| `MAGPIE_MODEL` / `--model` | `google/embeddinggemma-2` |
| `MAGPIE_DIM` / `--dim` | full model dim (Matryoshka where supported; e.g. `128..=768` for EmbeddingGemma 2) |
| `MAGPIE_MAX_LENGTH` / `--max-length` | model default (`2048` for EmbeddingGemma 2; `512` for Nomic/BERT/Qwen3-0.6B) |
| `MAGPIE_DEVICE` / `--device` | `auto` (Metal on macOS when available; else CPU). Use `cpu` to force CPU. |
| `MAGPIE_CACHE_DIR` / `--cache-dir` | `$XDG_CACHE_HOME/magpie` or `~/.cache/magpie` |
| `MAGPIE_ADDR` / `--addr` | `127.0.0.1:8182` |
| `MAGPIE_IDLE_UNLOAD` / `--idle-unload` | `10m` (`0` disables; also `30s`, `1h`, …) |

Canonical model ids include the dim when truncated (e.g. `google/embeddinggemma-2:256`). Weights land under Magpie's cache.

## Design notes

- A registry maps aliases and repos to GGUF files. The llama.cpp backend sits behind an `Embedder` trait.
- `serve` can unload idle weights and reload on the next inference request.
- `embed` and `POST /v1/embeddings` share the same request/response JSON.
- CI uses a mock backend (no model download).
- `llama-cpp-2` is pinned to a git commit until a crates.io release supports EmbeddingGemma 2.

## License

MIT
