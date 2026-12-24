package protocol

// SyncRequest is the JSON body for `magpie sync` and POST /sync.
type SyncRequest struct {
	Namespace string      `json:"namespace"`
	Full      bool        `json:"full"`
	Upsert    []UpsertDoc `json:"upsert"`
	DeleteIDs []string    `json:"delete_ids"`
}

// UpsertDoc is one document to embed and store.
type UpsertDoc struct {
	ID   string `json:"id"`
	Hash string `json:"hash"`
	Text string `json:"text"`
}

// SyncResponse is returned by sync.
type SyncResponse struct {
	Synced  int `json:"synced"`
	Deleted int `json:"deleted"`
}

// SearchRequest is the JSON body for `magpie search` and POST /search.
// CandidateIDs is a pointer so omitted/null means "search whole namespace",
// while a present empty array means "return no results".
type SearchRequest struct {
	Namespace    string    `json:"namespace"`
	Query        string    `json:"query"`
	Limit        int       `json:"limit"`
	CandidateIDs *[]string `json:"candidate_ids"`
}

// SearchResponse is returned by search.
type SearchResponse struct {
	Items []SearchItem `json:"items"`
}

// SearchItem is one ranked hit.
type SearchItem struct {
	ID      string  `json:"id"`
	Score   float64 `json:"score"`
	Snippet string  `json:"snippet,omitempty"`
}

// HealthResponse is returned by GET /health.
type HealthResponse struct {
	OK      bool   `json:"ok"`
	Ready   bool   `json:"ready"`
	Model   string `json:"model"`
	Version string `json:"version"`
	Error   string `json:"error,omitempty"`
}
