package store

import "testing"

func TestCosineSimilarity(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{1, 0, 0}
	if got := CosineSimilarity(a, b); got < 0.999 {
		t.Fatalf("identical vectors: got %v", got)
	}
	c := []float32{0, 1, 0}
	if got := CosineSimilarity(a, c); got > 0.001 {
		t.Fatalf("orthogonal vectors: got %v", got)
	}
	if got := CosineSimilarity(a, []float32{1, 0}); got != 0 {
		t.Fatalf("mismatched length: got %v", got)
	}
	if got := CosineSimilarity(nil, nil); got != 0 {
		t.Fatalf("nil: got %v", got)
	}
}

func TestEncodeDecodeEmbedding(t *testing.T) {
	in := []float32{0.5, -0.25, 1.0, 0}
	blob, err := EncodeEmbedding(in)
	if err != nil {
		t.Fatal(err)
	}
	out, err := DecodeEmbedding(blob)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(in) {
		t.Fatalf("len %d want %d", len(out), len(in))
	}
	for i := range in {
		if out[i] != in[i] {
			t.Fatalf("idx %d: got %v want %v", i, out[i], in[i])
		}
	}
}
