package store

import (
	"context"
	"path/filepath"
	"testing"
)

func TestStoreUpsertGetDelete(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.db")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	ctx := context.Background()
	doc := Document{
		Namespace: "/ns",
		ID:        "a",
		Hash:      "sha256:1",
		Model:     "mock",
		Text:      "hello world",
		Embedding: []float32{1, 0, 0},
	}
	if err := s.Upsert(ctx, doc); err != nil {
		t.Fatal(err)
	}

	meta, ok, err := s.GetMeta(ctx, "/ns", "a")
	if err != nil || !ok {
		t.Fatalf("meta: ok=%v err=%v", ok, err)
	}
	if meta.Hash != "sha256:1" || meta.Model != "mock" {
		t.Fatalf("meta %+v", meta)
	}

	docs, err := s.List(ctx, "/ns", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 1 || docs[0].Text != "hello world" {
		t.Fatalf("list: %+v", docs)
	}

	ids := []string{"a", "missing"}
	docs, err = s.List(ctx, "/ns", &ids)
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 1 {
		t.Fatalf("filtered list len=%d", len(docs))
	}

	empty := []string{}
	docs, err = s.List(ctx, "/ns", &empty)
	if err != nil {
		t.Fatal(err)
	}
	if docs != nil && len(docs) != 0 {
		t.Fatalf("empty candidate list should be empty, got %+v", docs)
	}

	n, err := s.Delete(ctx, "/ns", "a")
	if err != nil || n != 1 {
		t.Fatalf("delete n=%d err=%v", n, err)
	}
	_, ok, err = s.GetMeta(ctx, "/ns", "a")
	if err != nil || ok {
		t.Fatalf("expected missing after delete, ok=%v err=%v", ok, err)
	}
}

func TestGetMetas(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.db")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	_ = s.Upsert(ctx,
		Document{Namespace: "n", ID: "1", Hash: "h1", Model: "m", Embedding: []float32{1}},
		Document{Namespace: "n", ID: "2", Hash: "h2", Model: "m", Embedding: []float32{0, 1}},
	)
	metas, err := s.GetMetas(ctx, "n", []string{"1", "2", "3"})
	if err != nil {
		t.Fatal(err)
	}
	if len(metas) != 2 || metas["1"].Hash != "h1" || metas["2"].Hash != "h2" {
		t.Fatalf("%+v", metas)
	}
}
