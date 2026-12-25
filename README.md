# Magpie

Local semantic search and embedding for any corpus. One Rust binary, no cloud, no Ollama: `fastembed` runs pure-Rust Candle backends (default: Google's EmbeddingGemma 2, 270M); SQLite stores unit-normalized vectors; cosine ranking is a plain dot product. No ONNX Runtime unless you opt in.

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
# Download/cache google/embeddinggemma-2 under ~/.cache/magpie
magpie setup

# Index chunks (stdin JSON → stdout JSON)
echo '{
  "namespace": "/abs/path/to/project",
  "upsert": [
    {"id": "src/main.rs:1", "hash": "sha256:abc", "text": "fn main() {}"}
  ],
  "delete_ids": []
}' | magpie sync

# Search
echo '{
  "namespace": "/abs/path/to/project",
  "query": "program entrypoint",
  "limit": 10
}' | magpie search

# Warm HTTP daemon (model stays in memory)
magpie serve
```

`sync` and `search` load model weights lazily: unchanged hashes, delete-only syncs, and `candidate_ids: []` searches finish without downloading or initializing a model. `setup` and `serve` warm the model eagerly.

## Commands

| Command | Role |
|---------|------|
| `magpie setup` | Download/initialize the model; verify it embeds |
| `magpie sync` | Upsert/delete vectors (JSON I/O) |
| `magpie search` | Rank by cosine similarity (JSON I/O) |
| `magpie serve` | HTTP on `127.0.0.1:8182` |
| `magpie version` | Print version |

Flags / env (on subcommands): `--model` / `MAGPIE_MODEL`, `--dim` / `MAGPIE_DIM`, `--max-length` / `MAGPIE_MAX_LENGTH`, `--device` / `MAGPIE_DEVICE`, `--cache-dir` / `MAGPIE_CACHE_DIR`, `--db` / `MAGPIE_DB`, `--addr` / `MAGPIE_ADDR`.

## Models

Pick by short alias or Hugging Face repo id (`--model` / `MAGPIE_MODEL`):

| Alias | Repo | Backend |
|-------|------|---------|
| `embeddinggemma-2` (default) | `google/embeddinggemma-2` | Candle EmbeddingGemma 2 |
| `nomic-v2-moe` | `nomic-ai/nomic-embed-text-v2-moe` | Candle Nomic v2 MoE |
| `mxbai-embed-large` | `mixedbread-ai/mxbai-embed-large-v1` | Candle BERT |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | Candle Qwen3 |

Custom repos that look like a known family are routed by name heuristics. With `--features onnx`, fastembed `EmbeddingModel` names (e.g. `NomicEmbedTextV15Q`) are also accepted.

## HTTP

Same JSON contracts as the CLI:

- `POST /sync`
- `POST /search`
- `GET /health` → `{ "status", "model", "ready" }`

Blocking embedding runs on `spawn_blocking`; SIGINT/SIGTERM shut the server down cleanly.

## JSON protocol

### Sync request → response

```json
{
  "namespace": "/abs/path",
  "full": false,
  "upsert": [{"id": "...", "hash": "sha256:...", "text": "..."}],
  "delete_ids": ["..."]
}
```

```json
{"synced": 1, "deleted": 1}
```

Skips re-embedding when stored `hash` and `model` already match. `full: true` never wipes unmentioned IDs—batch a full rebuild with explicit `upsert` / `delete_ids`.

### Search request → response

```json
{
  "namespace": "/abs/path",
  "query": "search terms",
  "limit": 30,
  "candidate_ids": ["id1", "id2"]
}
```

```json
{"items": [{"id": "...", "score": 0.84, "snippet": "..."}]}
```

Omit `candidate_ids` (or pass `null`) to search the whole namespace. An empty array `[]` returns no hits. `limit` defaults to 30 when omitted or `0`.

## Configuration

| Variable / flag | Default |
|-----------------|---------|
| `MAGPIE_MODEL` / `--model` | `google/embeddinggemma-2` |
| `MAGPIE_DIM` / `--dim` | full model dim (Matryoshka where supported; e.g. `128..=768` for EmbeddingGemma 2) |
| `MAGPIE_MAX_LENGTH` / `--max-length` | model default (`2048` for EmbeddingGemma 2; `512` for Nomic/BERT/Qwen3-0.6B) |
| `MAGPIE_DEVICE` / `--device` | `auto` (Metal on macOS when available; else CPU). Use `cpu` to force CPU. |
| `MAGPIE_CACHE_DIR` / `--cache-dir` | `$XDG_CACHE_HOME/magpie` or `~/.cache/magpie` |
| `MAGPIE_DB` / `--db` | `$XDG_DATA_HOME/magpie/magpie.db` or `~/.local/share/magpie/magpie.db` |
| `MAGPIE_ADDR` / `--addr` | `127.0.0.1:8182` |

Stored model ids include the dim when truncated (e.g. `google/embeddinggemma-2:256`), so changing `--dim` triggers a clean re-embed. Weights land under Magpie's cache via `FASTEMBED_CACHE_DIR`.

## Design notes

- Modular registry routes aliases/repos to Candle (or optional ONNX) backends behind an `Embedder` trait.
- `sync` / `search` use a lazy loader; unused models are never downloaded.
- CI uses a mock backend (no model download).
- Vectors are L2-normalized `f32` blobs in SQLite, keyed by `(namespace, id)`.
- Default builds: no `ort` / `ort-sys` / ONNX Runtime.

## License

MIT
