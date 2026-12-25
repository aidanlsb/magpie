# Magpie

Local semantic search and embedding for any corpus. One Rust binary, no cloud, no Ollama: `fastembed` runs Google's EmbeddingGemma 2 (270M) on a pure-Rust Candle backend; SQLite stores unit-normalized vectors; cosine ranking is a plain dot product. No ONNX Runtime.

On macOS (Apple Silicon), builds enable Candle Metal automatically and prefer BF16 on the GPU. Elsewhere (and with `--device cpu`) inference uses CPU F32. Never F16 — EmbeddingGemma 2 overflows float16.

## Install

```bash
cargo install --path .
# or
cargo build --release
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

## Commands

| Command | Role |
|---------|------|
| `magpie setup` | Download/initialize the model; verify it embeds |
| `magpie sync` | Upsert/delete vectors (JSON I/O) |
| `magpie search` | Rank by cosine similarity (JSON I/O) |
| `magpie serve` | HTTP on `127.0.0.1:8182` |
| `magpie version` | Print version |

Flags / env (on subcommands): `--model` / `MAGPIE_MODEL`, `--dim` / `MAGPIE_DIM`, `--max-length` / `MAGPIE_MAX_LENGTH`, `--device` / `MAGPIE_DEVICE`, `--cache-dir` / `MAGPIE_CACHE_DIR`, `--db` / `MAGPIE_DB`, `--addr` / `MAGPIE_ADDR`.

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
| `MAGPIE_DIM` / `--dim` | `768` (Matryoshka; valid `128..=768`) |
| `MAGPIE_MAX_LENGTH` / `--max-length` | `2048` (valid `1..=8192`; lower = less RAM on 8 GB machines) |
| `MAGPIE_DEVICE` / `--device` | `auto` (`metal`+BF16 on macOS when available; else CPU F32). Use `cpu` to force CPU. |
| `MAGPIE_CACHE_DIR` / `--cache-dir` | `$XDG_CACHE_HOME/magpie` or `~/.cache/magpie` |
| `MAGPIE_DB` / `--db` | `$XDG_DATA_HOME/magpie/magpie.db` or `~/.local/share/magpie/magpie.db` |
| `MAGPIE_ADDR` / `--addr` | `127.0.0.1:8182` |

`--model` is a Hugging Face repo id. Task prompts use EmbeddingGemma 2's `Document` / `SearchQuery` names from the repo. Stored model ids include the dim when truncated (e.g. `google/embeddinggemma-2:256`), so changing `--dim` triggers a clean re-embed.

Weights land under Magpie's cache directory via `FASTEMBED_CACHE_DIR` (what `fastembed::get_cache_dir()` reads).

## Design notes

- Embeddings sit behind an `Embedder` trait; CI uses a mock backend (no model download).
- Vectors are L2-normalized `f32` blobs in SQLite, keyed by `(namespace, id)`.
- Domain-agnostic: namespaces and IDs are opaque strings chosen by the caller.
- Pure Candle path: no `ort` / `ort-sys` / ONNX Runtime.

## License

MIT
