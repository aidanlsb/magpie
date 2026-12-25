# Magpie

A **stateless, Unix-style local embedding utility**: one Rust binary, a curated set of open-weight models, and a single OpenAI-compatible JSON API shared by stdin/stdout and HTTP.

Magpie only embeds. It owns no database and no vector index — callers store and search. Default backend is pure-Rust Candle via `fastembed` (Google EmbeddingGemma 2, 270M). No cloud, no Ollama, no ONNX Runtime unless you opt in.

On macOS (Apple Silicon), builds enable Candle Metal automatically. EmbeddingGemma 2 uses BF16 on Metal; other Candle models use F32. Force CPU with `--device cpu`.

## Install

```bash
cargo install --path .
# or
cargo build --release

# Optional: legacy ONNX models (pulls ort / ort-sys)
cargo build --release --features onnx
```

Requires Rust 1.88+.

## Quick start

```bash
# Cache google/embeddinggemma-2 under ~/.cache/magpie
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

| Alias | Repo | Backend |
|-------|------|---------|
| `embeddinggemma-2` (default) | `google/embeddinggemma-2` | Candle EmbeddingGemma 2 |
| `nomic-v2-moe` | `nomic-ai/nomic-embed-text-v2-moe` | Candle Nomic v2 MoE |
| `mxbai-embed-large` | `mixedbread-ai/mxbai-embed-large-v1` | Candle BERT |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | Candle Qwen3 |

Custom repos that look like a known family are routed by name heuristics. With `--features onnx`, fastembed `EmbeddingModel` names (e.g. `NomicEmbedTextV15Q`) are also accepted.

Matryoshka truncation: `--dim N` (where supported) yields a canonical id with a `:dim` suffix, e.g. `google/embeddinggemma-2:256`. EmbeddingGemma 2 supports `128..=768`; Qwen3-0.6B supports `1..=1024`.

## HTTP

Same JSON contract as `magpie embed`:

- `GET /health` → `{ "status": "ok", "model", "ready" }` (`ready` = weights loaded; never triggers a load)
- `POST /v1/embeddings` — OpenAI-compatible embeddings

Blocking work runs on `spawn_blocking`. SIGINT/SIGTERM shut the server down cleanly. Large inputs are embedded in bounded sub-batches of 32 texts.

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
| `encoding_format` | omit or `"float"` only; other values → `400` |

Symmetric models without query/document prompts treat `"query"` / `"document"` as plain embeds. The response always reports the served canonical id.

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

Weights land under Magpie's cache via `FASTEMBED_CACHE_DIR`.

## Design notes

- One wire schema: `magpie embed` and `POST /v1/embeddings` are interchangeable.
- Modular registry routes aliases/repos to Candle (or optional ONNX) behind an `Embedder` trait.
- `serve` can unload idle weights and reload on the next inference request.
- CI uses a mock backend (no model download). Default builds ship without `ort` / ONNX Runtime.

## License

MIT
