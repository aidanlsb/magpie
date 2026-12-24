package setup

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/aidanlsb/magpie/internal/cache"
	"github.com/aidanlsb/magpie/internal/config"
	"github.com/hybridgroup/yzma/pkg/download"
)

// Options controls setup behaviour.
type Options struct {
	Config  config.Config
	Stdout  io.Writer
	Upgrade bool // re-download llama.cpp even if present
}

// Run downloads llama.cpp shared libraries and the configured GGUF model into the cache.
// It is idempotent unless Upgrade is set for the libraries.
func Run(ctx context.Context, opts Options) error {
	out := opts.Stdout
	if out == nil {
		out = os.Stdout
	}
	cfg := opts.Config

	if err := cache.EnsureDir(cfg.CacheDir); err != nil {
		return fmt.Errorf("create cache dir: %w", err)
	}
	if err := cache.EnsureDir(cfg.LibDir); err != nil {
		return fmt.Errorf("create lib dir: %w", err)
	}
	if err := cache.EnsureDir(cfg.ModelsDir); err != nil {
		return fmt.Errorf("create models dir: %w", err)
	}

	fmt.Fprintf(out, "cache: %s\n", cfg.CacheDir)

	if err := ensureLibraries(ctx, out, cfg, opts.Upgrade); err != nil {
		return err
	}
	if err := ensureModel(ctx, out, cfg); err != nil {
		return err
	}

	fmt.Fprintln(out, "setup complete")
	return nil
}

func ensureLibraries(ctx context.Context, out io.Writer, cfg config.Config, upgrade bool) error {
	if !upgrade && download.AlreadyInstalled(cfg.LibDir) {
		fmt.Fprintf(out, "llama.cpp: already installed at %s\n", cfg.LibDir)
		return nil
	}

	processor := cfg.Processor
	cudaVersion := ""
	if processor == "" {
		if ok, ver := download.HasCUDA(); ok {
			processor = download.CUDA.String()
			cudaVersion = ver
			fmt.Fprintf(out, "llama.cpp: CUDA detected (%s)\n", ver)
		} else if runtime.GOOS == "darwin" {
			processor = download.Metal.String()
		} else {
			processor = download.CPU.String()
		}
	}

	fmt.Fprintf(out, "llama.cpp: installing %s/%s/%s → %s\n",
		runtime.GOOS, runtime.GOARCH, processor, cfg.LibDir)

	var installOpts []download.InstallOption
	if cudaVersion != "" {
		installOpts = append(installOpts, download.WithCUDAVersion(cudaVersion))
	}

	if err := download.GetWithContext(ctx, runtime.GOARCH, runtime.GOOS, processor, "", cfg.LibDir, download.ProgressTracker, installOpts...); err != nil {
		return fmt.Errorf("download llama.cpp: %w", err)
	}
	fmt.Fprintln(out, "llama.cpp: installed")
	return nil
}

func ensureModel(ctx context.Context, out io.Writer, cfg config.Config) error {
	dest := cfg.ModelPath()
	if st, err := os.Stat(dest); err == nil && st.Size() > 0 {
		fmt.Fprintf(out, "model: already present %s (%d bytes)\n", dest, st.Size())
		return nil
	}

	if cfg.ModelURL == "" {
		return fmt.Errorf("model URL is empty; set MAGPIE_MODEL_URL or use the default nomic-embed-text model")
	}

	fmt.Fprintf(out, "model: downloading %s\n", cfg.ModelURL)
	fmt.Fprintf(out, "model: → %s\n", dest)

	tmp := dest + ".partial"
	_ = os.Remove(tmp)
	if err := download.GetModelWithContext(ctx, cfg.ModelURL, tmp, download.ProgressTracker); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("download model: %w", err)
	}

	// go-getter may write a directory or rename; normalize to dest.
	if err := finalizeModelDownload(tmp, dest); err != nil {
		return err
	}

	st, err := os.Stat(dest)
	if err != nil {
		return fmt.Errorf("model missing after download: %w", err)
	}
	fmt.Fprintf(out, "model: ready (%d bytes)\n", st.Size())
	return nil
}

func finalizeModelDownload(tmp, dest string) error {
	info, err := os.Stat(tmp)
	if err != nil {
		// Sometimes go-getter writes directly using the basename into the parent.
		return fmt.Errorf("downloaded model not found at %s: %w", tmp, err)
	}
	if info.IsDir() {
		entries, err := os.ReadDir(tmp)
		if err != nil {
			return err
		}
		var gguf string
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".gguf") {
				gguf = filepath.Join(tmp, e.Name())
				break
			}
		}
		if gguf == "" && len(entries) == 1 && !entries[0].IsDir() {
			gguf = filepath.Join(tmp, entries[0].Name())
		}
		if gguf == "" {
			return fmt.Errorf("no model file found in %s", tmp)
		}
		if err := os.Rename(gguf, dest); err != nil {
			return err
		}
		_ = os.RemoveAll(tmp)
		return nil
	}
	return os.Rename(tmp, dest)
}
