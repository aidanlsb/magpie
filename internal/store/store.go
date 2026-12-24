package store

import (
	"context"
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	_ "modernc.org/sqlite"
)

// Document is one stored embedding row.
type Document struct {
	Namespace string
	ID        string
	Hash      string
	Model     string
	Text      string
	Embedding []float32
}

// Meta is the hash/model pair used for skip-if-unchanged sync.
type Meta struct {
	Hash  string
	Model string
}

// Store persists embeddings in SQLite.
type Store struct {
	db *sql.DB
}

// Open opens (or creates) a SQLite database at path.
func Open(path string) (*Store, error) {
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	// modernc sqlite is single-writer; keep a small pool.
	db.SetMaxOpenConns(1)

	s := &Store{db: db}
	if err := s.migrate(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

func (s *Store) migrate() error {
	const schema = `
CREATE TABLE IF NOT EXISTS embeddings (
  namespace TEXT NOT NULL,
  id TEXT NOT NULL,
  hash TEXT NOT NULL,
  model TEXT NOT NULL,
  text TEXT NOT NULL DEFAULT '',
  embedding BLOB NOT NULL,
  dim INTEGER NOT NULL,
  updated_at INTEGER NOT NULL DEFAULT (strftime('%s','now')),
  PRIMARY KEY (namespace, id)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_namespace ON embeddings(namespace);
`
	_, err := s.db.Exec(schema)
	return err
}

// Close closes the database.
func (s *Store) Close() error {
	if s.db == nil {
		return nil
	}
	return s.db.Close()
}

// Upsert inserts or replaces documents.
func (s *Store) Upsert(ctx context.Context, docs ...Document) error {
	if len(docs) == 0 {
		return nil
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	stmt, err := tx.PrepareContext(ctx, `
INSERT INTO embeddings (namespace, id, hash, model, text, embedding, dim, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, strftime('%s','now'))
ON CONFLICT(namespace, id) DO UPDATE SET
  hash=excluded.hash,
  model=excluded.model,
  text=excluded.text,
  embedding=excluded.embedding,
  dim=excluded.dim,
  updated_at=excluded.updated_at
`)
	if err != nil {
		return err
	}
	defer stmt.Close()

	for _, d := range docs {
		blob, err := EncodeEmbedding(d.Embedding)
		if err != nil {
			return err
		}
		if _, err := stmt.ExecContext(ctx, d.Namespace, d.ID, d.Hash, d.Model, d.Text, blob, len(d.Embedding)); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// Delete removes documents by id within a namespace.
func (s *Store) Delete(ctx context.Context, namespace string, ids ...string) (int, error) {
	if len(ids) == 0 {
		return 0, nil
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer func() { _ = tx.Rollback() }()

	stmt, err := tx.PrepareContext(ctx, `DELETE FROM embeddings WHERE namespace = ? AND id = ?`)
	if err != nil {
		return 0, err
	}
	defer stmt.Close()

	var n int64
	for _, id := range ids {
		res, err := stmt.ExecContext(ctx, namespace, id)
		if err != nil {
			return 0, err
		}
		c, _ := res.RowsAffected()
		n += c
	}
	if err := tx.Commit(); err != nil {
		return 0, err
	}
	return int(n), nil
}

// GetMeta returns stored hash and model for (namespace, id).
func (s *Store) GetMeta(ctx context.Context, namespace, id string) (Meta, bool, error) {
	var m Meta
	err := s.db.QueryRowContext(ctx,
		`SELECT hash, model FROM embeddings WHERE namespace = ? AND id = ?`,
		namespace, id,
	).Scan(&m.Hash, &m.Model)
	if err == sql.ErrNoRows {
		return Meta{}, false, nil
	}
	if err != nil {
		return Meta{}, false, err
	}
	return m, true, nil
}

// GetMetas returns hash/model for many ids. Missing ids are omitted.
func (s *Store) GetMetas(ctx context.Context, namespace string, ids []string) (map[string]Meta, error) {
	out := make(map[string]Meta, len(ids))
	if len(ids) == 0 {
		return out, nil
	}
	// Batch in chunks to keep SQL size bounded.
	const chunk = 200
	for i := 0; i < len(ids); i += chunk {
		end := i + chunk
		if end > len(ids) {
			end = len(ids)
		}
		part := ids[i:end]
		placeholders := make([]string, len(part))
		args := make([]any, 0, 1+len(part))
		args = append(args, namespace)
		for j, id := range part {
			placeholders[j] = "?"
			args = append(args, id)
		}
		q := fmt.Sprintf(
			`SELECT id, hash, model FROM embeddings WHERE namespace = ? AND id IN (%s)`,
			strings.Join(placeholders, ","),
		)
		rows, err := s.db.QueryContext(ctx, q, args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var id string
			var m Meta
			if err := rows.Scan(&id, &m.Hash, &m.Model); err != nil {
				rows.Close()
				return nil, err
			}
			out[id] = m
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return nil, err
		}
		rows.Close()
	}
	return out, nil
}

// List returns documents in a namespace.
// If ids is nil, all documents in the namespace are returned.
// If ids is non-nil (including empty), only those ids are returned.
func (s *Store) List(ctx context.Context, namespace string, ids *[]string) ([]Document, error) {
	if ids != nil && len(*ids) == 0 {
		return nil, nil
	}

	var (
		rows *sql.Rows
		err  error
	)
	if ids == nil {
		rows, err = s.db.QueryContext(ctx,
			`SELECT namespace, id, hash, model, text, embedding FROM embeddings WHERE namespace = ?`,
			namespace,
		)
	} else {
		placeholders := make([]string, len(*ids))
		args := make([]any, 0, 1+len(*ids))
		args = append(args, namespace)
		for i, id := range *ids {
			placeholders[i] = "?"
			args = append(args, id)
		}
		q := fmt.Sprintf(
			`SELECT namespace, id, hash, model, text, embedding FROM embeddings WHERE namespace = ? AND id IN (%s)`,
			strings.Join(placeholders, ","),
		)
		rows, err = s.db.QueryContext(ctx, q, args...)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var docs []Document
	for rows.Next() {
		var d Document
		var blob []byte
		if err := rows.Scan(&d.Namespace, &d.ID, &d.Hash, &d.Model, &d.Text, &blob); err != nil {
			return nil, err
		}
		d.Embedding, err = DecodeEmbedding(blob)
		if err != nil {
			return nil, err
		}
		docs = append(docs, d)
	}
	return docs, rows.Err()
}

// EncodeEmbedding packs float32 values as little-endian bytes.
func EncodeEmbedding(v []float32) ([]byte, error) {
	if len(v) == 0 {
		return nil, fmt.Errorf("empty embedding")
	}
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return buf, nil
}

// DecodeEmbedding unpacks little-endian float32 bytes.
func DecodeEmbedding(b []byte) ([]float32, error) {
	if len(b) == 0 || len(b)%4 != 0 {
		return nil, fmt.Errorf("invalid embedding blob length %d", len(b))
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out, nil
}
