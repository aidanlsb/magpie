package config

import (
	"path/filepath"
	"testing"
)

func TestDefaultPrefixes(t *testing.T) {
	doc, query := DefaultPrefixes("nomic-embed-text-v1.5")
	if doc != "search_document: " || query != "search_query: " {
		t.Fatalf("%q %q", doc, query)
	}
	doc, query = DefaultPrefixes("embeddinggemma-300M")
	if doc != "" || query != "" {
		t.Fatalf("unknown should be empty: %q %q", doc, query)
	}
}

func TestLoadEnv(t *testing.T) {
	t.Setenv("MAGPIE_CACHE_DIR", "/tmp/magpie-cfg-test")
	t.Setenv("MAGPIE_ADDR", "127.0.0.1:9999")
	t.Setenv("MAGPIE_MODEL", "nomic-embed-text-v1.5")
	t.Setenv("MAGPIE_DOC_PREFIX", "")
	t.Setenv("MAGPIE_QUERY_PREFIX", "")

	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Addr != "127.0.0.1:9999" {
		t.Fatalf("addr %s", cfg.Addr)
	}
	if cfg.DocumentPrefix != "search_document: " {
		t.Fatalf("doc prefix %q", cfg.DocumentPrefix)
	}
	if cfg.ModelPath() != filepath.Join(cfg.ModelsDir, DefaultModelFile) {
		t.Fatalf("model path %s", cfg.ModelPath())
	}
}
