package embed

import (
	"context"
	"hash/fnv"
	"strings"
	"sync"
)

// Mock is a deterministic, dependency-free Embedder for tests.
// It maps tokenized text into a fixed-size bag-of-words style vector.
type Mock struct {
	mu         sync.Mutex
	model      string
	dim        int
	docPrefix  string
	queryPref  string
	closed     bool
	embedCalls int
}

// NewMock returns a Mock embedder with the given model name and dimension.
func NewMock(model string, dim int) *Mock {
	if dim <= 0 {
		dim = 32
	}
	if model == "" {
		model = "mock"
	}
	return &Mock{model: model, dim: dim}
}

// WithPrefixes sets document/query prefixes on the mock.
func (m *Mock) WithPrefixes(doc, query string) *Mock {
	m.docPrefix = doc
	m.queryPref = query
	return m
}

func (m *Mock) Model() string { return m.model }
func (m *Mock) Dim() int      { return m.dim }
func (m *Mock) Ready() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return !m.closed
}

func (m *Mock) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closed = true
	return nil
}

// EmbedCalls returns how many Embed invocations occurred.
func (m *Mock) EmbedCalls() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.embedCalls
}

func (m *Mock) Embed(ctx context.Context, text string, kind Kind) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, ErrClosed
	}
	m.embedCalls++
	dim := m.dim
	docP, queryP := m.docPrefix, m.queryPref
	m.mu.Unlock()

	prefix := docP
	if kind == KindQuery {
		prefix = queryP
	}
	text = ApplyPrefix(text, prefix)

	vec := make([]float32, dim)
	for _, tok := range tokenize(text) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(tok))
		idx := int(h.Sum32()) % dim
		if idx < 0 {
			idx = -idx
		}
		vec[idx] += 1
	}
	return Normalize(vec), nil
}

func tokenize(s string) []string {
	fields := strings.Fields(strings.ToLower(s))
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		f = strings.Trim(f, ".,;:!?\"'`()[]{}")
		if f != "" {
			out = append(out, f)
		}
	}
	return out
}
