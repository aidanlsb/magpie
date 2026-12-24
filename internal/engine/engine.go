package engine

import (
	"context"
	"fmt"
	"sort"
	"unicode/utf8"

	"github.com/aidanlsb/magpie/internal/embed"
	"github.com/aidanlsb/magpie/internal/protocol"
	"github.com/aidanlsb/magpie/internal/store"
)

const defaultSearchLimit = 30
const maxSnippetRunes = 240

// Engine coordinates embedding and storage for sync/search.
type Engine struct {
	Store    *store.Store
	Embedder embed.Embedder
}

// Sync applies upserts and deletes per the wire contract.
// Unchanged (namespace, id) rows whose hash and model already match are skipped.
// full:true does not wipe unmentioned IDs; callers send explicit delete_ids.
func (e *Engine) Sync(ctx context.Context, req protocol.SyncRequest) (protocol.SyncResponse, error) {
	var resp protocol.SyncResponse
	if req.Namespace == "" {
		return resp, fmt.Errorf("namespace is required")
	}
	if e.Store == nil || e.Embedder == nil {
		return resp, fmt.Errorf("engine not configured")
	}

	model := e.Embedder.Model()

	if len(req.DeleteIDs) > 0 {
		n, err := e.Store.Delete(ctx, req.Namespace, req.DeleteIDs...)
		if err != nil {
			return resp, fmt.Errorf("delete: %w", err)
		}
		resp.Deleted = n
	}

	if len(req.Upsert) == 0 {
		return resp, nil
	}

	ids := make([]string, len(req.Upsert))
	for i, u := range req.Upsert {
		if u.ID == "" {
			return resp, fmt.Errorf("upsert[%d]: id is required", i)
		}
		if u.Hash == "" {
			return resp, fmt.Errorf("upsert[%d]: hash is required", i)
		}
		ids[i] = u.ID
	}

	metas, err := e.Store.GetMetas(ctx, req.Namespace, ids)
	if err != nil {
		return resp, fmt.Errorf("lookup metas: %w", err)
	}

	var toEmbed []protocol.UpsertDoc
	for _, u := range req.Upsert {
		if m, ok := metas[u.ID]; ok && m.Hash == u.Hash && m.Model == model {
			continue
		}
		toEmbed = append(toEmbed, u)
	}

	docs := make([]store.Document, 0, len(toEmbed))
	for _, u := range toEmbed {
		if err := ctx.Err(); err != nil {
			return resp, err
		}
		vec, err := e.Embedder.Embed(ctx, u.Text, embed.KindDocument)
		if err != nil {
			return resp, fmt.Errorf("embed %q: %w", u.ID, err)
		}
		docs = append(docs, store.Document{
			Namespace: req.Namespace,
			ID:        u.ID,
			Hash:      u.Hash,
			Model:     model,
			Text:      u.Text,
			Embedding: vec,
		})
	}

	if err := e.Store.Upsert(ctx, docs...); err != nil {
		return resp, fmt.Errorf("upsert: %w", err)
	}
	resp.Synced = len(docs)
	return resp, nil
}

// Search ranks documents by cosine similarity to the query embedding.
func (e *Engine) Search(ctx context.Context, req protocol.SearchRequest) (protocol.SearchResponse, error) {
	resp := protocol.SearchResponse{Items: []protocol.SearchItem{}}
	if req.Namespace == "" {
		return resp, fmt.Errorf("namespace is required")
	}
	if req.Query == "" {
		return resp, fmt.Errorf("query is required")
	}
	if e.Store == nil || e.Embedder == nil {
		return resp, fmt.Errorf("engine not configured")
	}

	limit := req.Limit
	if limit <= 0 {
		limit = defaultSearchLimit
	}

	// Present empty candidate_ids => empty result set.
	if req.CandidateIDs != nil && len(*req.CandidateIDs) == 0 {
		return resp, nil
	}

	qvec, err := e.Embedder.Embed(ctx, req.Query, embed.KindQuery)
	if err != nil {
		return resp, fmt.Errorf("embed query: %w", err)
	}

	docs, err := e.Store.List(ctx, req.Namespace, req.CandidateIDs)
	if err != nil {
		return resp, fmt.Errorf("list: %w", err)
	}

	type scored struct {
		id, snippet string
		score        float64
	}
	hits := make([]scored, 0, len(docs))
	for _, d := range docs {
		score := store.CosineSimilarity(qvec, d.Embedding)
		hits = append(hits, scored{
			id:      d.ID,
			snippet: truncateSnippet(d.Text, maxSnippetRunes),
			score:   score,
		})
	}

	sort.Slice(hits, func(i, j int) bool {
		if hits[i].score == hits[j].score {
			return hits[i].id < hits[j].id
		}
		return hits[i].score > hits[j].score
	})

	if len(hits) > limit {
		hits = hits[:limit]
	}

	resp.Items = make([]protocol.SearchItem, len(hits))
	for i, h := range hits {
		resp.Items[i] = protocol.SearchItem{
			ID:      h.id,
			Score:   h.score,
			Snippet: h.snippet,
		}
	}
	return resp, nil
}

func truncateSnippet(s string, maxRunes int) string {
	if maxRunes <= 0 || s == "" {
		return s
	}
	if utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	return string(runes[:maxRunes]) + "…"
}
