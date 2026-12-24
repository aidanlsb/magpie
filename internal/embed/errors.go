package embed

import "errors"

var (
	// ErrClosed is returned when Embed is called after Close.
	ErrClosed = errors.New("embedder closed")
	// ErrNotReady is returned when the model is not loaded.
	ErrNotReady = errors.New("embedder not ready")
	// ErrEmptyText is returned for empty embedding input.
	ErrEmptyText = errors.New("empty text")
)
