package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/aidanlsb/magpie/internal/embed"
	"github.com/aidanlsb/magpie/internal/engine"
	"github.com/aidanlsb/magpie/internal/protocol"
	"github.com/aidanlsb/magpie/internal/store"
)

func TestVersionAndHelp(t *testing.T) {
	if code := Run([]string{"version"}); code != 0 {
		t.Fatalf("version exit %d", code)
	}
	if code := Run([]string{"help"}); code != 0 {
		t.Fatalf("help exit %d", code)
	}
	if code := Run([]string{"nope"}); code != 2 {
		t.Fatalf("unknown exit %d", code)
	}
}

func TestJSONProtocolRoundTripWithMock(t *testing.T) {
	// Exercise the same wire types the CLI uses, via engine (CLI loads yzma).
	st, err := store.Open(filepath.Join(t.TempDir(), "cli.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	eng := &engine.Engine{Store: st, Embedder: embed.NewMock("mock", 24)}

	syncReq := protocol.SyncRequest{
		Namespace: "/abs/path",
		Upsert: []protocol.UpsertDoc{
			{ID: "doc1", Hash: "sha256:1", Text: "hello semantic world"},
		},
		DeleteIDs: []string{"missing"},
	}
	raw, _ := json.Marshal(syncReq)
	var decoded protocol.SyncRequest
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	syncResp, err := eng.Sync(context.Background(), decoded)
	if err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(syncResp)
	if err != nil {
		t.Fatal(err)
	}
	var check protocol.SyncResponse
	if err := json.Unmarshal(out, &check); err != nil {
		t.Fatal(err)
	}
	if check.Synced != 1 {
		t.Fatalf("%+v", check)
	}

	searchReq := protocol.SearchRequest{Namespace: "/abs/path", Query: "semantic", Limit: 5}
	searchResp, err := eng.Search(context.Background(), searchReq)
	if err != nil {
		t.Fatal(err)
	}
	if len(searchResp.Items) != 1 || searchResp.Items[0].ID != "doc1" {
		t.Fatalf("%+v", searchResp)
	}
}

func TestDecodeEncodeHelpers(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	oldIn, oldOut := os.Stdin, os.Stdout
	os.Stdin = r
	var buf bytes.Buffer
	// encodeStdoutJSON writes to os.Stdout; swap with a pipe reader we drain.
	or, ow, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = ow
	defer func() {
		os.Stdin = oldIn
		os.Stdout = oldOut
	}()

	go func() {
		_, _ = io.WriteString(w, `{"namespace":"/n","query":"q","limit":1}`)
		_ = w.Close()
	}()

	var req protocol.SearchRequest
	if err := decodeStdinJSON(&req); err != nil {
		t.Fatal(err)
	}
	if req.Namespace != "/n" || req.Query != "q" {
		t.Fatalf("%+v", req)
	}

	done := make(chan struct{})
	go func() {
		_, _ = io.Copy(&buf, or)
		close(done)
	}()
	if code := encodeStdoutJSON(protocol.SearchResponse{Items: []protocol.SearchItem{}}); code != 0 {
		t.Fatalf("encode exit %d", code)
	}
	_ = ow.Close()
	<-done
	if !bytes.Contains(buf.Bytes(), []byte(`"items"`)) {
		t.Fatalf("stdout %s", buf.String())
	}
}
