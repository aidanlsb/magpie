package embed

import (
	"context"
	"math"
	"testing"
)

func TestApplyPrefix(t *testing.T) {
	if got := ApplyPrefix("hello", "search_document: "); got != "search_document: hello" {
		t.Fatalf("got %q", got)
	}
	if got := ApplyPrefix("search_document: hello", "search_document: "); got != "search_document: hello" {
		t.Fatalf("idempotent: got %q", got)
	}
	if got := ApplyPrefix("hello", ""); got != "hello" {
		t.Fatalf("empty prefix: got %q", got)
	}
}

func TestNormalize(t *testing.T) {
	v := Normalize([]float32{3, 4})
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if math.Abs(sum-1) > 1e-5 {
		t.Fatalf("norm^2=%v", sum)
	}
}

func TestMockEmbedDeterministic(t *testing.T) {
	m := NewMock("mock", 16).WithPrefixes("doc: ", "query: ")
	ctx := context.Background()
	a, err := m.Embed(ctx, "cats and dogs", KindDocument)
	if err != nil {
		t.Fatal(err)
	}
	b, err := m.Embed(ctx, "cats and dogs", KindDocument)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 16 {
		t.Fatalf("dim %d", len(a))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("non-deterministic at %d", i)
		}
	}
	q, err := m.Embed(ctx, "cats", KindQuery)
	if err != nil {
		t.Fatal(err)
	}
	// Different prefix should change the vector vs document embedding of same text.
	d, err := m.Embed(ctx, "cats", KindDocument)
	if err != nil {
		t.Fatal(err)
	}
	same := true
	for i := range q {
		if q[i] != d[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("expected query/document prefixes to change embedding")
	}
	if m.EmbedCalls() < 4 {
		t.Fatalf("calls=%d", m.EmbedCalls())
	}
}
