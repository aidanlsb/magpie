package cache

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDirPrecedence(t *testing.T) {
	t.Setenv("MAGPIE_CACHE_DIR", "/tmp/magpie-custom")
	t.Setenv("XDG_CACHE_HOME", "/tmp/xdg")
	dir, err := Dir()
	if err != nil {
		t.Fatal(err)
	}
	if dir != "/tmp/magpie-custom" {
		t.Fatalf("got %s", dir)
	}

	t.Setenv("MAGPIE_CACHE_DIR", "")
	dir, err = Dir()
	if err != nil {
		t.Fatal(err)
	}
	if dir != filepath.Join("/tmp/xdg", "magpie") {
		t.Fatalf("got %s", dir)
	}
}

func TestHelpers(t *testing.T) {
	root := t.TempDir()
	if LibDir(root) != filepath.Join(root, "lib") {
		t.Fatal(LibDir(root))
	}
	if ModelsDir(root) != filepath.Join(root, "models") {
		t.Fatal(ModelsDir(root))
	}
	if DefaultDBPath(root) != filepath.Join(root, "magpie.db") {
		t.Fatal(DefaultDBPath(root))
	}
	if err := EnsureDir(filepath.Join(root, "a", "b")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "a", "b")); err != nil {
		t.Fatal(err)
	}
}
