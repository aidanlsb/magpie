//! SQLite vector store for unit-normalized embeddings.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

/// Stored chunk row (without the embedding blob).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMeta {
    pub namespace: String,
    pub id: String,
    pub hash: String,
    pub model: String,
    pub snippet: Option<String>,
}

/// A loaded vector row used for search ranking.
#[derive(Debug, Clone)]
pub struct ChunkVector {
    pub id: String,
    pub snippet: Option<String>,
    pub embedding: Vec<f32>,
}

/// SQLite-backed vector store keyed by `(namespace, id)`.
pub struct VectorStore {
    conn: Connection,
}

impl VectorStore {
    /// Open (or create) the database at `path` and ensure schema.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create db parent {}", parent.display()))?;
        }
        let conn =
            Connection::open(path).with_context(|| format!("open sqlite db {}", path.display()))?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// In-memory store for tests.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("open in-memory sqlite")?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    fn migrate(&self) -> Result<()> {
        self.conn
            .execute_batch(
                r#"
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS chunks (
                    namespace TEXT NOT NULL,
                    id TEXT NOT NULL,
                    hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    snippet TEXT,
                    embedding BLOB NOT NULL,
                    PRIMARY KEY (namespace, id)
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_namespace
                    ON chunks(namespace);
                "#,
            )
            .context("migrate schema")?;
        Ok(())
    }

    /// Return stored hash+model for a chunk, if present.
    pub fn get_meta(&self, namespace: &str, id: &str) -> Result<Option<ChunkMeta>> {
        self.conn
            .query_row(
                "SELECT namespace, id, hash, model, snippet FROM chunks WHERE namespace = ?1 AND id = ?2",
                params![namespace, id],
                |row| {
                    Ok(ChunkMeta {
                        namespace: row.get(0)?,
                        id: row.get(1)?,
                        hash: row.get(2)?,
                        model: row.get(3)?,
                        snippet: row.get(4)?,
                    })
                },
            )
            .optional()
            .context("get chunk meta")
    }

    /// Upsert a chunk vector.
    pub fn upsert(
        &self,
        namespace: &str,
        id: &str,
        hash: &str,
        model: &str,
        snippet: Option<&str>,
        embedding: &[f32],
    ) -> Result<()> {
        let blob = embedding_to_bytes(embedding);
        self.conn
            .execute(
                r#"
                INSERT INTO chunks (namespace, id, hash, model, snippet, embedding)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(namespace, id) DO UPDATE SET
                    hash = excluded.hash,
                    model = excluded.model,
                    snippet = excluded.snippet,
                    embedding = excluded.embedding
                "#,
                params![namespace, id, hash, model, snippet, blob],
            )
            .context("upsert chunk")?;
        Ok(())
    }

    /// Delete one chunk by id within a namespace. Returns true if a row was removed.
    pub fn delete(&self, namespace: &str, id: &str) -> Result<bool> {
        let n = self
            .conn
            .execute(
                "DELETE FROM chunks WHERE namespace = ?1 AND id = ?2",
                params![namespace, id],
            )
            .context("delete chunk")?;
        Ok(n > 0)
    }

    /// Load all vectors in a namespace, optionally restricted to `candidate_ids`.
    ///
    /// When `candidate_ids` is `Some`, only those IDs are returned (missing IDs omitted).
    pub fn load_vectors(
        &self,
        namespace: &str,
        candidate_ids: Option<&[String]>,
    ) -> Result<Vec<ChunkVector>> {
        match candidate_ids {
            None => self.load_all(namespace),
            Some([]) => Ok(Vec::new()),
            Some(ids) => self.load_candidates(namespace, ids),
        }
    }

    fn load_all(&self, namespace: &str) -> Result<Vec<ChunkVector>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, snippet, embedding FROM chunks WHERE namespace = ?1")
            .context("prepare load_all")?;
        let rows = stmt
            .query_map(params![namespace], |row| {
                let id: String = row.get(0)?;
                let snippet: Option<String> = row.get(1)?;
                let blob: Vec<u8> = row.get(2)?;
                Ok((id, snippet, blob))
            })
            .context("query load_all")?;

        let mut out = Vec::new();
        for row in rows {
            let (id, snippet, blob) = row.context("read chunk row")?;
            out.push(ChunkVector {
                id,
                snippet,
                embedding: bytes_to_embedding(&blob)?,
            });
        }
        Ok(out)
    }

    fn load_candidates(&self, namespace: &str, ids: &[String]) -> Result<Vec<ChunkVector>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut stmt = self
            .conn
            .prepare("SELECT id, snippet, embedding FROM chunks WHERE namespace = ?1 AND id = ?2")
            .context("prepare load_candidates")?;
        for id in ids {
            let row = stmt
                .query_row(params![namespace, id], |row| {
                    let id: String = row.get(0)?;
                    let snippet: Option<String> = row.get(1)?;
                    let blob: Vec<u8> = row.get(2)?;
                    Ok((id, snippet, blob))
                })
                .optional()
                .context("query candidate")?;
            if let Some((id, snippet, blob)) = row {
                out.push(ChunkVector {
                    id,
                    snippet,
                    embedding: bytes_to_embedding(&blob)?,
                });
            }
        }
        Ok(out)
    }

    /// Count chunks in a namespace (tests / diagnostics).
    pub fn count(&self, namespace: &str) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM chunks WHERE namespace = ?1",
                params![namespace],
                |row| row.get(0),
            )
            .context("count chunks")?;
        Ok(n as usize)
    }
}

/// Cosine similarity for unit-normalized vectors (dot product).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn embedding_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

fn bytes_to_embedding(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        anyhow::bail!(
            "embedding blob length {} is not a multiple of 4",
            bytes.len()
        );
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Truncate text for optional snippet storage.
pub fn truncate_snippet(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in text.chars().enumerate() {
        if i >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_get_delete() {
        let store = VectorStore::open_in_memory().unwrap();
        store
            .upsert("/ns", "a", "sha256:1", "mock", Some("hello"), &[1.0, 0.0])
            .unwrap();
        let meta = store.get_meta("/ns", "a").unwrap().unwrap();
        assert_eq!(meta.hash, "sha256:1");
        assert!(store.delete("/ns", "a").unwrap());
        assert!(store.get_meta("/ns", "a").unwrap().is_none());
    }

    #[test]
    fn candidate_filter() {
        let store = VectorStore::open_in_memory().unwrap();
        store
            .upsert("/ns", "a", "h1", "m", Some("A"), &[1.0, 0.0])
            .unwrap();
        store
            .upsert("/ns", "b", "h2", "m", Some("B"), &[0.0, 1.0])
            .unwrap();
        let all = store.load_vectors("/ns", None).unwrap();
        assert_eq!(all.len(), 2);
        let empty = store.load_vectors("/ns", Some(&[])).unwrap();
        assert!(empty.is_empty());
        let only_b = store
            .load_vectors("/ns", Some(&["b".into(), "missing".into()]))
            .unwrap();
        assert_eq!(only_b.len(), 1);
        assert_eq!(only_b[0].id, "b");
    }

    #[test]
    fn cosine_unit_vectors() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
    }
}
