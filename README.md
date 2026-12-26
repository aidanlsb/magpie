# Magpie

A **stateless, Unix-style local embedding utility**: one binary, a curated set of open-weight models, and a single OpenAI-compatible JSON API shared by stdin/stdout and HTTP.

Magpie only embeds. It owns no database and no vector index — callers store and search. llama.cpp is built in and runs GGUF models (default: Google EmbeddingGemma 2, 270M, at 8 bits). No cloud, no Ollama.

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
# Cache google/embeddinggemma-2 (310 MB) under ~/.cache/magpie
magpie setup

# One-shot: stdin JSON → stdout JSON (same schema as POST /v1/embeddings)
echo '{"input": ["hello world", "another passage"]}' | magpie embed

# Warm local HTTP daemon (default 127.0.0.1:8182)
magpie serve
# Keep weights resident: magpie serve --idle-unload 0
```

`setup` downloads and warms the model. `embed` loads on first inference. `serve` loads lazily by default and unloads after `--idle-unload` (`10m`; `0` disables and warms eagerly).

## Commands

| Command | Role |
|---------|------|
| `magpie setup` | Download/initialize the model; verify it embeds |
| `magpie embed` | One-shot embeddings (JSON I/O ≡ `POST /v1/embeddings`) |
| `magpie serve` | HTTP daemon on `127.0.0.1:8182` |
| `magpie version` | Print version |

Flags / env (per subcommand): `--model` / `MAGPIE_MODEL`, `--dim` / `MAGPIE_DIM`, `--max-length` / `MAGPIE_MAX_LENGTH`, `--device` / `MAGPIE_DEVICE`, `--cache-dir` / `MAGPIE_CACHE_DIR`, `--addr` / `MAGPIE_ADDR`, `--idle-unload` / `MAGPIE_IDLE_UNLOAD` (serve only).

## Models

Pick by short alias or Hugging Face repo id (`--model` / `MAGPIE_MODEL`):

| Alias | Repo | Weights |
|-------|------|---------|
| `embeddinggemma-2` (default) | `google/embeddinggemma-2` | 8-bit, `ggml-org/embeddinggemma-2-GGUF` |
| `nomic-v2-moe` | `nomic-ai/nomic-embed-text-v2-moe` | 8-bit, `nomic-ai/nomic-embed-text-v2-moe-GGUF` |
| `mxbai-embed-large` | `mixedbread-ai/mxbai-embed-large-v1` | 16-bit, same repo |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | 8-bit, `Qwen/Qwen3-Embedding-0.6B-GGUF` |

A custom repo works if its name shows one of these families and it holds a GGUF file. Magpie picks the `Q8_0` file if there is one.

Matryoshka truncation: `--dim N` (where supported) yields a canonical id with a `:dim` suffix, e.g. `google/embeddinggemma-2:256`. EmbeddingGemma 2 supports `128..=768`; Qwen3-0.6B supports `1..=1024`.

## HTTP

Same JSON contract as `magpie embed`:

- `GET /health` → `{ "status": "ok", "model", "ready" }` (`ready` = weights loaded; answers at once, even during a load, and never triggers one)
- `POST /v1/embeddings` — OpenAI-compatible embeddings

Requests take turns on the model, one model call each (up to 16 texts or about 2,048 tokens), so a short query does not wait for a whole bulk request. When too many requests are waiting, new ones get `503`. If a client disconnects, the rest of its request is dropped. SIGINT/SIGTERM shut the server down cleanly.

```bash
magpie serve --dim 256

# Verbatim (OpenAI-compatible default): omit model / input_type
curl -s http://127.0.0.1:8182/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input": ["title: none | text: hello world", "another passage"]}'

# Optional Magpie query/document prompts
curl -s http://127.0.0.1:8182/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input": "search terms", "input_type": "query"}'
```

```bash
echo '{"input": "search terms", "input_type": "query"}' | magpie embed
```

### Request fields

| Field | Rules |
|-------|--------|
| `input` | string or non-empty array of strings (required) |
| `model` | optional; omit/`null` → served model. If set, must **exactly** match the canonical served id (including `:dim`). Aliases like `embeddinggemma-2` → `404` / CLI error |
| `input_type` | omit/`null` → verbatim (`embed_raw`); `"query"` / `"document"` → model prompts; anything else → `400` |
| `encoding_format` | omit or `"float"` → array of numbers; `"base64"` → little-endian `f32` bytes in base64; other values → `400` |
| `dimensions` | optional; must equal the served vector size, else `400`. Choose the size with `--dim` |
| `user` | accepted and ignored |

Any other field is an error, and so are token arrays in `input`. The response has no `usage`. HTTP errors use OpenAI's JSON shape: `{"error": {"message", "type", "param", "code"}}`.

Symmetric models without query/document prompts treat `"query"` / `"document"` as plain embeds. The response always reports the served canonical id.

### OpenAI Python client

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8182/v1", api_key="unused")
client.embeddings.create(
    model="google/embeddinggemma-2",
    input="search terms",
    extra_body={"input_type": "query"},  # omit to embed verbatim
)
```

### Example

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

## Configuration

| Variable / flag | Default |
|-----------------|---------|
| `MAGPIE_MODEL` / `--model` | `google/embeddinggemma-2` |
| `MAGPIE_DIM` / `--dim` | full model dim (Matryoshka where supported) |
| `MAGPIE_MAX_LENGTH` / `--max-length` | model default (`2048` for EmbeddingGemma 2; `512` for Nomic/BERT/Qwen3-0.6B) |
| `MAGPIE_DEVICE` / `--device` | `auto` (Metal on macOS when available; else CPU). Use `cpu` to force CPU |
| `MAGPIE_CACHE_DIR` / `--cache-dir` | `$XDG_CACHE_HOME/magpie` or `~/.cache/magpie` |
| `MAGPIE_ADDR` / `--addr` | `127.0.0.1:8182` |
| `MAGPIE_IDLE_UNLOAD` / `--idle-unload` | `10m` (`0` disables; also `30s`, `1h`, …) |

Weights land under Magpie's cache.

## Design notes

- One wire schema: `magpie embed` and `POST /v1/embeddings` are interchangeable.
- A registry maps aliases and repos to GGUF files. The llama.cpp backend sits behind an `Embedder` trait.
- One thread owns the model. It loads the weights, rotates between requests and unloads when idle.
- CI uses a mock backend (no model download).
- `llama-cpp-2` is pinned to a git commit until a crates.io release supports EmbeddingGemma 2.

## License

MIT
