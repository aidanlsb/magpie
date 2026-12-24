package setup

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFinalizeModelDownloadFile(t *testing.T) {
	dir := t.TempDir()
	tmp := filepath.Join(dir, "model.partial")
	dest := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(tmp, []byte("gguf"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := finalizeModelDownload(tmp, dest); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "gguf" {
		t.Fatalf("%q", b)
	}
}

func TestFinalizeModelDownloadDir(t *testing.T) {
	dir := t.TempDir()
	tmp := filepath.Join(dir, "model.partial")
	dest := filepath.Join(dir, "out.gguf")
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "inner.gguf"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := finalizeModelDownload(tmp, dest); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dest); err != nil {
		t.Fatal(err)
	}
}
