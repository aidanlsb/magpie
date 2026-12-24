package protocol

import (
	"encoding/json"
	"testing"
)

func TestCandidateIDsNullVsEmpty(t *testing.T) {
	var req SearchRequest
	if err := json.Unmarshal([]byte(`{"namespace":"/n","query":"q"}`), &req); err != nil {
		t.Fatal(err)
	}
	if req.CandidateIDs != nil {
		t.Fatal("omitted should be nil")
	}

	if err := json.Unmarshal([]byte(`{"namespace":"/n","query":"q","candidate_ids":null}`), &req); err != nil {
		t.Fatal(err)
	}
	if req.CandidateIDs != nil {
		t.Fatal("null should be nil")
	}

	if err := json.Unmarshal([]byte(`{"namespace":"/n","query":"q","candidate_ids":[]}`), &req); err != nil {
		t.Fatal(err)
	}
	if req.CandidateIDs == nil || len(*req.CandidateIDs) != 0 {
		t.Fatalf("empty array: %+v", req.CandidateIDs)
	}
}

func TestSyncWireShape(t *testing.T) {
	raw := `{"namespace":"/abs/path","full":false,"upsert":[{"id":"a","hash":"sha256:x","text":"hi"}],"delete_ids":["b"]}`
	var req SyncRequest
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatal(err)
	}
	if req.Namespace != "/abs/path" || len(req.Upsert) != 1 || req.Upsert[0].ID != "a" || len(req.DeleteIDs) != 1 {
		t.Fatalf("%+v", req)
	}
	out, err := json.Marshal(SyncResponse{Synced: 1, Deleted: 1})
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != `{"synced":1,"deleted":1}` {
		t.Fatalf("%s", out)
	}
}
