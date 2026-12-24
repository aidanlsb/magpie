package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/aidanlsb/magpie/internal/cache"
	"github.com/aidanlsb/magpie/internal/config"
	"github.com/aidanlsb/magpie/internal/embed"
	"github.com/aidanlsb/magpie/internal/engine"
	"github.com/aidanlsb/magpie/internal/protocol"
	"github.com/aidanlsb/magpie/internal/server"
	"github.com/aidanlsb/magpie/internal/setup"
	"github.com/aidanlsb/magpie/internal/store"
	"github.com/aidanlsb/magpie/internal/version"
)

// Run is the CLI entrypoint. Returns a process exit code.
func Run(args []string) int {
	if len(args) < 1 {
		printUsage(os.Stderr)
		return 2
	}
	cmd, rest := args[0], args[1:]
	switch cmd {
	case "setup":
		return runSetup(rest)
	case "sync":
		return runSync(rest)
	case "search":
		return runSearch(rest)
	case "serve":
		return runServe(rest)
	case "version", "-version", "--version":
		fmt.Println(version.BuildInfo())
		return 0
	case "help", "-h", "--help":
		printUsage(os.Stdout)
		return 0
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		printUsage(os.Stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintf(w, `magpie — local semantic search and embeddings

Usage:
  magpie setup  [--upgrade] [--model NAME] [--model-url URL] [--model-file FILE] [--cache DIR]
  magpie sync   [--db PATH] [--model NAME] [--model-file FILE] [--lib DIR] [--cache DIR]
  magpie search [--db PATH] [--model NAME] [--model-file FILE] [--lib DIR] [--cache DIR]
  magpie serve  [--addr HOST:PORT] [--db PATH] [--model NAME] [--model-file FILE] [--lib DIR]
  magpie version

Commands:
  setup   Download llama.cpp libraries and the GGUF embedding model
  sync    Upsert/delete documents (JSON on stdin → JSON on stdout)
  search  Semantic search (JSON on stdin → JSON on stdout)
  serve   Warm HTTP daemon (POST /sync, POST /search, GET /health)
  version Print version/build info

Environment:
  MAGPIE_CACHE_DIR, XDG_CACHE_HOME, MAGPIE_ADDR, MAGPIE_DB,
  MAGPIE_MODEL, MAGPIE_MODEL_URL, MAGPIE_MODEL_FILE,
  MAGPIE_DOC_PREFIX, MAGPIE_QUERY_PREFIX, MAGPIE_LIB_DIR,
  MAGPIE_PROCESSOR, MAGPIE_CONTEXT_SIZE, MAGPIE_BATCH_SIZE, MAGPIE_THREADS
`)
}

func runSetup(args []string) int {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	upgrade := fs.Bool("upgrade", false, "re-download llama.cpp libraries")
	model := fs.String("model", "", "model name identity")
	modelURL := fs.String("model-url", "", "GGUF download URL")
	modelFile := fs.String("model-file", "", "GGUF filename or absolute path")
	cacheDir := fs.String("cache", "", "cache directory")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	cfg, err := config.Load(func(c *config.Config) {
		applyCacheOverride(c, *cacheDir)
		if *model != "" {
			c.ModelName = *model
			doc, query := config.DefaultPrefixes(*model)
			if os.Getenv("MAGPIE_DOC_PREFIX") == "" {
				c.DocumentPrefix = doc
			}
			if os.Getenv("MAGPIE_QUERY_PREFIX") == "" {
				c.QueryPrefix = query
			}
		}
		if *modelURL != "" {
			c.ModelURL = *modelURL
		}
		if *modelFile != "" {
			c.ModelFile = *modelFile
		}
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	if err := setup.Run(context.Background(), setup.Options{Config: cfg, Upgrade: *upgrade}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func runSync(args []string) int {
	cfg, code := loadRuntimeConfig("sync", args)
	if code != 0 {
		return code
	}
	eng, cleanup, err := openEngine(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer cleanup()

	var req protocol.SyncRequest
	if err := decodeStdinJSON(&req); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	resp, err := eng.Sync(context.Background(), req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return encodeStdoutJSON(resp)
}

func runSearch(args []string) int {
	cfg, code := loadRuntimeConfig("search", args)
	if code != 0 {
		return code
	}
	eng, cleanup, err := openEngine(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer cleanup()

	var req protocol.SearchRequest
	if err := decodeStdinJSON(&req); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	resp, err := eng.Search(context.Background(), req)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return encodeStdoutJSON(resp)
}

func runServe(args []string) int {
	cfg, code := loadRuntimeConfig("serve", args)
	if code != 0 {
		return code
	}
	eng, cleanup, err := openEngine(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer cleanup()

	fmt.Fprintf(os.Stderr, "magpie serve listening on http://%s (model=%s)\n", cfg.Addr, cfg.ModelName)
	srv := &server.Server{Addr: cfg.Addr, Engine: eng}
	if err := srv.ListenAndServe(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func loadRuntimeConfig(name string, args []string) (config.Config, int) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	db := fs.String("db", "", "sqlite database path")
	model := fs.String("model", "", "model name identity")
	modelFile := fs.String("model-file", "", "GGUF filename or absolute path")
	libDir := fs.String("lib", "", "llama.cpp library directory")
	addr := fs.String("addr", "", "listen address")
	cacheDir := fs.String("cache", "", "cache directory")
	if err := fs.Parse(args); err != nil {
		return config.Config{}, 2
	}
	cfg, err := config.Load(func(c *config.Config) {
		applyCacheOverride(c, *cacheDir)
		if *db != "" {
			c.DBPath = *db
		}
		if *model != "" {
			c.ModelName = *model
			doc, query := config.DefaultPrefixes(*model)
			if os.Getenv("MAGPIE_DOC_PREFIX") == "" {
				c.DocumentPrefix = doc
			}
			if os.Getenv("MAGPIE_QUERY_PREFIX") == "" {
				c.QueryPrefix = query
			}
		}
		if *modelFile != "" {
			c.ModelFile = *modelFile
		}
		if *libDir != "" {
			c.LibDir = *libDir
		}
		if *addr != "" {
			c.Addr = *addr
		}
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return config.Config{}, 1
	}
	return cfg, 0
}

func applyCacheOverride(c *config.Config, cacheDir string) {
	if cacheDir == "" {
		return
	}
	c.CacheDir = cacheDir
	c.LibDir = cache.LibDir(cacheDir)
	c.ModelsDir = cache.ModelsDir(cacheDir)
	if os.Getenv("MAGPIE_DB") == "" {
		c.DBPath = cache.DefaultDBPath(cacheDir)
	}
}

func openEngine(cfg config.Config) (*engine.Engine, func(), error) {
	if err := os.MkdirAll(filepath.Dir(cfg.DBPath), 0o755); err != nil {
		return nil, nil, err
	}
	st, err := store.Open(cfg.DBPath)
	if err != nil {
		return nil, nil, err
	}
	emb, err := embed.NewYzma(embed.YzmaOptions{
		LibDir:         cfg.LibDir,
		ModelPath:      cfg.ModelPath(),
		ModelName:      cfg.ModelName,
		DocumentPrefix: cfg.DocumentPrefix,
		QueryPrefix:    cfg.QueryPrefix,
		ContextSize:    cfg.ContextSize,
		BatchSize:      cfg.BatchSize,
		Threads:        cfg.Threads,
	})
	if err != nil {
		_ = st.Close()
		return nil, nil, fmt.Errorf("embedder: %w (run `magpie setup` first)", err)
	}
	eng := &engine.Engine{Store: st, Embedder: emb}
	return eng, func() {
		_ = emb.Close()
		_ = st.Close()
	}, nil
}

func decodeStdinJSON(v any) error {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return fmt.Errorf("invalid JSON: %w", err)
	}
	return nil
}

func encodeStdoutJSON(v any) int {
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
