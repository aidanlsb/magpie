package cache

import (
	"os"
	"path/filepath"
)

const (
	envCacheDir     = "MAGPIE_CACHE_DIR"
	envXDGCacheHome = "XDG_CACHE_HOME"
	appDirName      = "magpie"
)

// Dir returns the Magpie cache root.
// Precedence: MAGPIE_CACHE_DIR, then $XDG_CACHE_HOME/magpie, then ~/.cache/magpie.
func Dir() (string, error) {
	if v := os.Getenv(envCacheDir); v != "" {
		return filepath.Clean(v), nil
	}
	if xdg := os.Getenv(envXDGCacheHome); xdg != "" {
		return filepath.Join(xdg, appDirName), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".cache", appDirName), nil
}

// EnsureDir creates dir and parents if needed.
func EnsureDir(dir string) error {
	return os.MkdirAll(dir, 0o755)
}

// LibDir returns the llama.cpp shared-library directory under the cache root.
func LibDir(cacheDir string) string {
	return filepath.Join(cacheDir, "lib")
}

// ModelsDir returns the GGUF model directory under the cache root.
func ModelsDir(cacheDir string) string {
	return filepath.Join(cacheDir, "models")
}

// DefaultDBPath returns the default SQLite database path.
func DefaultDBPath(cacheDir string) string {
	return filepath.Join(cacheDir, "magpie.db")
}
