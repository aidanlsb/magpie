package engine

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/aidanlsb/magpie/internal/embed"
	"github.com/aidanlsb/magpie/internal/protocol"
	"github.com/aidanlsb/magpie/internal/store"
)

func newTestEngine(t *testing.T) *Engine {
	t.Helper()
	path := filepath.Join(t.TempDir(), "t.db")
	st, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return &Engine{
		Store:    st,
		Embedder: embed.NewMock("mock-model", 32).WithPrefixes("search_document: ", "search_query: "),
	}
}

func TestSyncSkipsMatchingHashAndModel(t *testing.T) {
	e := newTestEngine(t)
	ctx := context.Background()
	req := protocol.SyncRequest{
		Namespace: "/proj",
		Upsert: []protocol.UpsertDoc{
			{ID: "1", Hash: "sha256:aaa", Text: "alpha beta gamma"},
			{ID: "2", Hash: "sha256:bbb", Text: "delta epsilon"},
		},
	}
	resp, err := e.Sync(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Synced != 2 {
		t.Fatalf("synced=%d", resp.Synced)
	}
	calls := e.Embedder.(*embed.Mock).EmbedCalls()

	resp, err = e.Sync(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Synced != 0 {
		t.Fatalf("expected skip, synced=%d", resp.Synced)
	}
	if e.Embedder.(*embed.Mock).EmbedCalls() != calls {
		t.Fatal("embedder should not be called on hash/model match")
	}

	// Hash change re-embeds only that doc.
	req.Upsert = []protocol.UpsertDoc{
		{ID: "1", Hash: "sha256:aaa-new", Text: "alpha beta gamma changed"},
		{ID: "2", Hash: "sha256:bbb", Text: "delta epsilon"},
	}
	resp, err = e.Sync(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Synced != 1 {
		t.Fatalf("synced=%d want 1", resp.Synced)
	}
}

func TestSyncFullDoesNotWipeUnmentioned(t *testing.T) {
	e := newTestEngine(t)
	ctx := context.Background()
	_, err := e.Sync(ctx, protocol.SyncRequest{
		Namespace: "/proj",
		Full:      true,
		Upsert: []protocol.UpsertDoc{
			{ID: "keep", Hash: "h1", Text: "keep me"},
			{ID: "gone", Hash: "h2", Text: "delete later"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Batched full sync mentioning only "keep" must not remove "gone".
	resp, err := e.Sync(ctx, protocol.SyncRequest{
		Namespace: "/proj",
		Full:      true,
		Upsert: []protocol.UpsertDoc{
			{ID: "keep", Hash: "h1", Text: "keep me"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Synced != 0 {
		t.Fatalf("synced=%d", resp.Synced)
	}

	docs, err := e.Store.List(ctx, "/proj", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 2 {
		t.Fatalf("expected 2 docs after partial full sync, got %d", len(docs))
	}

	resp, err = e.Sync(ctx, protocol.SyncRequest{
		Namespace: "/proj",
		DeleteIDs: []string{"gone"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Deleted != 1 {
		t.Fatalf("deleted=%d", resp.Deleted)
	}
}

func TestSearchRankingAndCandidates(t *testing.T) {
	e := newTestEngine(t)
	ctx := context.Background()
	_, err := e.Sync(ctx, protocol.SyncRequest{
		Namespace: "/ns",
		Upsert: []protocol.UpsertDoc{
			{ID: "cats", Hash: "1", Text: "cats meow and purr"},
			{ID: "dogs", Hash: "2", Text: "dogs bark and fetch"},
			{ID: "birds", Hash: "3", Text: "birds fly and sing"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	resp, err := e.Search(ctx, protocol.SearchRequest{
		Namespace: "/ns",
		Query:     "cats meow",
		Limit:     10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Items) == 0 {
		t.Fatal("expected hits")
	}
	if resp.Items[0].ID != "cats" {
		t.Fatalf("top hit=%s score=%v items=%+v", resp.Items[0].ID, resp.Items[0].Score, resp.Items)
	}
	if resp.Items[0].Snippet == "" {
		t.Fatal("expected snippet")
	}

	// Empty candidate_ids => empty results.
	empty := []string{}
	resp, err = e.Search(ctx, protocol.SearchRequest{
		Namespace:    "/ns",
		Query:        "cats",
		CandidateIDs: &empty,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Items) != 0 {
		t.Fatalf("empty candidates: %+v", resp.Items)
	}

	onlyDogs := []string{"dogs"}
	resp, err = e.Search(ctx, protocol.SearchRequest{
		Namespace:    "/ns",
		Query:        "cats meow",
		CandidateIDs: &onlyDogs,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Items) != 1 || resp.Items[0].ID != "dogs" {
		t.Fatalf("restricted: %+v", resp.Items)
	}
}

func TestSyncRequiresNamespace(t *testing.T) {
	e := newTestEngine(t)
	_, err := e.Sync(context.Background(), protocol.SyncRequest{})
	if err == nil {
		t.Fatal("expected error")
	}
}
