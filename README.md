# Magpie

Local semantic search and embeddings. One binary, two transports (CLI JSON and a warm HTTP daemon), pure Go, no CGO.

Magpie embeds text with a local GGUF model via [yzma](https://github.com/hybridgroup/yzma) (pure-Go FFI to `llama.cpp`), stores vectors in SQLite (`modernc.org/sqlite`), and ranks with cosine similarity in Go. It is domain-agnostic: callers supply namespaces, ids, hashes, and text.

## Install

```bash
go install github.com/aidanlsb/magpie/cmd/magpie@latest
```

Or build from source:

```bash
CGO_ENABLED=0 go build -o magpie ./cmd/magpie
```

## Setup

Downloads prebuilt `llama.cpp` shared libraries and the configured GGUF model into the cache directory (`MAGPIE_CACHE_DIR`, else `$XDG_CACHE_HOME/magpie`, else `~/.cache/magpie`). Idempotent.

```bash
magpie setup
```

Default model: **nomic-embed-text-v1.5** (Q8_0 GGUF), with task prefixes `search_document: ` / `search_query: `.

Swap models with flags or env:

```bash
magpie setup --model embeddinggemma-300M \
  --model-url 'https://…/model.gguf' \
  --model-file embeddinggemma-300M.gguf
```

## CLI

### Sync

JSON on stdin → JSON on stdout. Non-zero exit and stderr on error.

```bash
echo '{"namespace":"/abs/path","full":false,"upsert":[{"id":"1","hash":"sha256:…","text":"…"}],"delete_ids":["2"]}' \
  | magpie sync
# {"synced":1,"deleted":1}
```

Rows whose stored `hash` and `model` already match are skipped (no re-embed). `full: true` does **not** wipe ids omitted from a batch; send explicit `delete_ids`. Large syncs may be split across multiple requests.

### Search

```bash
echo '{"namespace":"/abs/path","query":"search terms","limit":30}' | magpie search
# {"items":[{"id":"1","score":0.84,"snippet":"…"}]}
```

`candidate_ids` is optional: omit/null searches the whole namespace; a present empty array `[]` returns no items; otherwise results are restricted to those ids. Ordered by descending cosine similarity.

### Serve

Keeps the GGUF model loaded for fast queries (default `127.0.0.1:8182`).

```bash
magpie serve --addr 127.0.0.1:8182
```

| Method | Path | Body |
|--------|------|------|
| `POST` | `/sync` | same as `magpie sync` |
| `POST` | `/search` | same as `magpie search` |
| `GET` | `/health` | readiness / model status |

Inference is serialized for concurrent HTTP requests. SIGINT/SIGTERM shut down cleanly.

### Version

```bash
magpie version
```

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `MAGPIE_CACHE_DIR` | `~/.cache/magpie` (or `$XDG_CACHE_HOME/magpie`) | Cache root (`lib/`, `models/`, DB) |
| `MAGPIE_ADDR` | `127.0.0.1:8182` | `serve` listen address |
| `MAGPIE_DB` | `$cache/magpie.db` | SQLite path |
| `MAGPIE_MODEL` | `nomic-embed-text-v1.5` | Model identity stored with rows |
| `MAGPIE_MODEL_FILE` | `nomic-embed-text-v1.5.Q8_0.gguf` | Filename under `models/` or absolute path |
| `MAGPIE_MODEL_URL` | Hugging Face nomic Q8_0 URL | Used by `setup` |
| `MAGPIE_DOC_PREFIX` / `MAGPIE_QUERY_PREFIX` | nomic defaults when applicable | Task prefixes |
| `MAGPIE_LIB_DIR` | `$cache/lib` | `llama.cpp` shared libraries |
| `MAGPIE_PROCESSOR` | auto (CUDA/Metal/CPU) | yzma download target |
| `MAGPIE_CONTEXT_SIZE` / `MAGPIE_BATCH_SIZE` / `MAGPIE_THREADS` | `8192` / `2048` / auto | llama.cpp context |

## Development

```bash
go test ./...
go vet ./...
CGO_ENABLED=0 go build ./...
```

Embedding is behind an `Embedder` interface; unit tests use a deterministic mock and never download GGUF weights.
