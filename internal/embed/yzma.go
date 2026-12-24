package embed

import (
	"context"
	"fmt"
	"os"
	"sync"

	"github.com/hybridgroup/yzma/pkg/llama"
)

// YzmaOptions configures the llama.cpp embedding backend.
type YzmaOptions struct {
	LibDir         string
	ModelPath      string
	ModelName      string
	DocumentPrefix string
	QueryPrefix    string
	ContextSize    int
	BatchSize      int
	Threads        int
	Pooling        string // mean (default), cls, last, none
	Verbose        bool
}

// YzmaEmbedder runs local GGUF embedding models via yzma (pure-Go FFI, no CGO).
type YzmaEmbedder struct {
	mu      sync.Mutex
	opts    YzmaOptions
	model   llama.Model
	ctx     llama.Context
	dim     int32
	ready   bool
	closed  bool
	libInit bool
}

// NewYzma loads llama.cpp libraries and the GGUF model.
func NewYzma(opts YzmaOptions) (*YzmaEmbedder, error) {
	if opts.LibDir == "" {
		return nil, fmt.Errorf("lib dir is required")
	}
	if opts.ModelPath == "" {
		return nil, fmt.Errorf("model path is required")
	}
	if opts.ModelName == "" {
		opts.ModelName = opts.ModelPath
	}
	if opts.BatchSize <= 0 {
		opts.BatchSize = 2048
	}
	if opts.Pooling == "" {
		opts.Pooling = "mean"
	}

	if _, err := os.Stat(opts.ModelPath); err != nil {
		return nil, fmt.Errorf("model file: %w", err)
	}

	e := &YzmaEmbedder{opts: opts}
	if err := e.init(); err != nil {
		return nil, err
	}
	return e, nil
}

func (e *YzmaEmbedder) init() error {
	if err := llama.Load(e.opts.LibDir); err != nil {
		return fmt.Errorf("load llama.cpp libraries from %s: %w", e.opts.LibDir, err)
	}
	if !e.opts.Verbose {
		llama.LogSet(llama.LogSilent())
	}
	if err := llama.Init(); err != nil {
		return fmt.Errorf("init llama.cpp: %w", err)
	}
	e.libInit = true

	model, err := llama.ModelLoadFromFile(e.opts.ModelPath, llama.ModelDefaultParams())
	if err != nil {
		e.shutdownLib()
		return fmt.Errorf("load model %s: %w", e.opts.ModelPath, err)
	}
	if model == 0 {
		e.shutdownLib()
		return fmt.Errorf("load model %s: empty handle", e.opts.ModelPath)
	}

	ctxParams := llama.ContextDefaultParams()
	if e.opts.ContextSize > 0 {
		ctxParams.NCtx = uint32(e.opts.ContextSize)
	}
	ctxParams.NBatch = uint32(e.opts.BatchSize)
	if e.opts.Threads > 0 {
		ctxParams.NThreads = int32(e.opts.Threads)
		ctxParams.NThreadsBatch = int32(e.opts.Threads)
	}
	ctxParams.PoolingType = parsePooling(e.opts.Pooling)
	ctxParams.Embeddings = 1

	lctx, err := llama.InitFromModel(model, ctxParams)
	if err != nil {
		llama.ModelFree(model)
		e.shutdownLib()
		return fmt.Errorf("init context: %w", err)
	}

	e.model = model
	e.ctx = lctx
	e.dim = llama.ModelNEmbd(model)
	e.ready = true
	return nil
}

func parsePooling(s string) llama.PoolingType {
	switch s {
	case "cls":
		return llama.PoolingTypeCLS
	case "last":
		return llama.PoolingTypeLast
	case "rank":
		return llama.PoolingTypeRank
	case "none":
		return llama.PoolingTypeNone
	default:
		return llama.PoolingTypeMean
	}
}

func (e *YzmaEmbedder) Model() string { return e.opts.ModelName }
func (e *YzmaEmbedder) Dim() int      { return int(e.dim) }

func (e *YzmaEmbedder) Ready() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.ready && !e.closed
}

func (e *YzmaEmbedder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	e.ready = false
	if e.ctx != 0 {
		llama.Free(e.ctx)
		e.ctx = 0
	}
	if e.model != 0 {
		llama.ModelFree(e.model)
		e.model = 0
	}
	e.shutdownLib()
	return nil
}

func (e *YzmaEmbedder) shutdownLib() {
	if e.libInit {
		llama.Close()
		e.libInit = false
	}
}

// Embed runs a single embedding under a mutex (llama.cpp context is not concurrent-safe).
func (e *YzmaEmbedder) Embed(ctx context.Context, text string, kind Kind) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if text == "" {
		return nil, ErrEmptyText
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || !e.ready {
		return nil, ErrNotReady
	}

	prefix := e.opts.DocumentPrefix
	if kind == KindQuery {
		prefix = e.opts.QueryPrefix
	}
	text = ApplyPrefix(text, prefix)

	vocab := llama.ModelGetVocab(e.model)
	tokens := llama.Tokenize(vocab, text, true, true)
	if len(tokens) == 0 {
		return nil, fmt.Errorf("tokenization produced no tokens")
	}

	batch := llama.BatchGetOne(tokens)
	ret, err := llama.Decode(e.ctx, batch)
	if err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	if ret != 0 {
		return nil, fmt.Errorf("decode returned %d", ret)
	}

	vec, err := llama.GetEmbeddingsSeq(e.ctx, 0, e.dim)
	if err != nil {
		return nil, fmt.Errorf("get embeddings: %w", err)
	}
	if len(vec) == 0 {
		return nil, fmt.Errorf("empty embedding vector")
	}

	// Copy out; Normalize mutates.
	out := make([]float32, len(vec))
	copy(out, vec)
	return Normalize(out), nil
}
