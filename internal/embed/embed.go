package embed

import (
	"context"
	"math"
)

// Kind selects document vs query task prefixes.
type Kind int

const (
	KindDocument Kind = iota
	KindQuery
)

// Embedder produces vector embeddings for text.
// Implementations must be safe for concurrent use unless documented otherwise;
// the yzma backend serializes inference internally.
type Embedder interface {
	// Model returns the model identity stored alongside embeddings.
	Model() string
	// Dim returns the embedding dimensionality, or 0 if unknown until first embed.
	Dim() int
	// Embed returns a L2-normalized float32 embedding for text.
	Embed(ctx context.Context, text string, kind Kind) ([]float32, error)
	// Ready reports whether the backend can serve embeddings.
	Ready() bool
	// Close releases resources.
	Close() error
}

// ApplyPrefix prepends a task prefix when non-empty and not already present.
func ApplyPrefix(text, prefix string) string {
	if prefix == "" {
		return text
	}
	if len(text) >= len(prefix) && text[:len(prefix)] == prefix {
		return text
	}
	return prefix + text
}

// Normalize L2-normalizes vec in place and returns it.
// A zero vector is left unchanged.
func Normalize(vec []float32) []float32 {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	if sum == 0 {
		return vec
	}
	inv := float32(1.0 / math.Sqrt(sum))
	for i := range vec {
		vec[i] *= inv
	}
	return vec
}
