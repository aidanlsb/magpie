package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/aidanlsb/magpie/internal/embed"
	"github.com/aidanlsb/magpie/internal/engine"
	"github.com/aidanlsb/magpie/internal/protocol"
	"github.com/aidanlsb/magpie/internal/store"
)

func testServer(t *testing.T) *Server {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "t.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return &Server{
		Engine: &engine.Engine{
			Store:    st,
			Embedder: embed.NewMock("mock", 16),
		},
	}
}

func TestHealthSyncSearch(t *testing.T) {
	s := testServer(t)
	h := s.Handler()

	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("health status %d body %s", rr.Code, rr.Body.String())
	}
	var health protocol.HealthResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &health); err != nil {
		t.Fatal(err)
	}
	if !health.OK || !health.Ready || health.Model != "mock" {
		t.Fatalf("%+v", health)
	}

	syncBody := protocol.SyncRequest{
		Namespace: "/x",
		Upsert: []protocol.UpsertDoc{
			{ID: "a", Hash: "h", Text: "semantic search rocks"},
			{ID: "b", Hash: "h2", Text: "unrelated apples"},
		},
	}
	raw, _ := json.Marshal(syncBody)
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/sync", bytes.NewReader(raw)))
	if rr.Code != http.StatusOK {
		t.Fatalf("sync %d %s", rr.Code, rr.Body.String())
	}
	var syncResp protocol.SyncResponse
	_ = json.Unmarshal(rr.Body.Bytes(), &syncResp)
	if syncResp.Synced != 2 {
		t.Fatalf("%+v", syncResp)
	}

	searchBody := protocol.SearchRequest{Namespace: "/x", Query: "semantic search", Limit: 5}
	raw, _ = json.Marshal(searchBody)
	rr = httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/search", bytes.NewReader(raw))
	h.ServeHTTP(rr, req.WithContext(context.Background()))
	if rr.Code != http.StatusOK {
		t.Fatalf("search %d %s", rr.Code, rr.Body.String())
	}
	var searchResp protocol.SearchResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &searchResp); err != nil {
		t.Fatal(err)
	}
	if len(searchResp.Items) == 0 || searchResp.Items[0].ID != "a" {
		t.Fatalf("%+v", searchResp)
	}
}
