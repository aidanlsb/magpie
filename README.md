# Magpie

Local semantic search and embedding for any corpus. One Rust binary, no cloud, no Ollama: `fastembed` loads an ONNX model on first use; SQLite stores unit-normalized vectors; cosine ranking is a plain dot product.

## Install

```bash
cargo install --path .
# or
cargo build --release
```

Requires a recent stable Rust (1.85+).

## Quick start

```bash
# Download/cache the default model (NomicEmbedTextV15Q) under ~/.cache/magpie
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

Global flags / env (also on subcommands): `--model` / `MAGPIE_MODEL`, `--cache-dir` / `MAGPIE_CACHE_DIR`, `--db` / `MAGPIE_DB`, `--addr` / `MAGPIE_ADDR`.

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
| `MAGPIE_MODEL` / `--model` | `NomicEmbedTextV15Q` |
| `MAGPIE_CACHE_DIR` / `--cache-dir` | `$XDG_CACHE_HOME/magpie` or `~/.cache/magpie` |
| `MAGPIE_DB` / `--db` | `$XDG_DATA_HOME/magpie/magpie.db` or `~/.local/share/magpie/magpie.db` |
| `MAGPIE_ADDR` / `--addr` | `127.0.0.1:8182` |

Model names are `fastembed` `EmbeddingModel` variants (`NomicEmbedTextV15`, `AllMiniLML6V2`, …). Nomic and E5 models get the usual query/document prefixes automatically.

## Design notes

- Embeddings sit behind an `Embedder` trait; CI uses a mock backend (no model download).
- Vectors are L2-normalized `f32` blobs in SQLite, keyed by `(namespace, id)`.
- Domain-agnostic: namespaces and IDs are opaque strings chosen by the caller.

## License

MIT
