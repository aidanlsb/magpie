package config

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/aidanlsb/magpie/internal/cache"
)

const (
	DefaultAddr      = "127.0.0.1:8182"
	DefaultModelName = "nomic-embed-text-v1.5"
	DefaultModelFile = "nomic-embed-text-v1.5.Q8_0.gguf"
	DefaultModelURL  = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf"
	DefaultBatchSize = 2048
	DefaultCtxSize   = 8192

	envAddr       = "MAGPIE_ADDR"
	envModel      = "MAGPIE_MODEL"
	envModelURL   = "MAGPIE_MODEL_URL"
	envModelFile  = "MAGPIE_MODEL_FILE"
	envDB         = "MAGPIE_DB"
	envDocPrefix  = "MAGPIE_DOC_PREFIX"
	envQueryPref  = "MAGPIE_QUERY_PREFIX"
	envLibDir     = "MAGPIE_LIB_DIR"
	envCtxSize    = "MAGPIE_CONTEXT_SIZE"
	envBatchSize  = "MAGPIE_BATCH_SIZE"
	envThreads    = "MAGPIE_THREADS"
	envProcessor  = "MAGPIE_PROCESSOR"
)

// Config holds runtime settings for Magpie.
type Config struct {
	CacheDir       string
	LibDir         string
	ModelsDir      string
	DBPath         string
	Addr           string
	ModelName      string
	ModelFile      string
	ModelURL       string
	DocumentPrefix string
	QueryPrefix    string
	ContextSize    int
	BatchSize      int
	Threads        int
	Processor      string // cpu, cuda, metal, ...
}

// ModelPath returns the absolute path to the configured GGUF file.
func (c Config) ModelPath() string {
	if filepath.IsAbs(c.ModelFile) {
		return c.ModelFile
	}
	return filepath.Join(c.ModelsDir, c.ModelFile)
}

// Load builds a Config from environment defaults, then applies optional overrides.
func Load(overrides ...func(*Config)) (Config, error) {
	cacheDir, err := cache.Dir()
	if err != nil {
		return Config{}, err
	}

	modelName := envOr(envModel, DefaultModelName)
	cfg := Config{
		CacheDir:       cacheDir,
		LibDir:         envOr(envLibDir, cache.LibDir(cacheDir)),
		ModelsDir:      cache.ModelsDir(cacheDir),
		DBPath:         envOr(envDB, cache.DefaultDBPath(cacheDir)),
		Addr:           envOr(envAddr, DefaultAddr),
		ModelName:      modelName,
		ModelFile:      envOr(envModelFile, defaultModelFile(modelName)),
		ModelURL:       envOr(envModelURL, defaultModelURL(modelName)),
		DocumentPrefix: os.Getenv(envDocPrefix),
		QueryPrefix:    os.Getenv(envQueryPref),
		ContextSize:    envInt(envCtxSize, DefaultCtxSize),
		BatchSize:      envInt(envBatchSize, DefaultBatchSize),
		Threads:        envInt(envThreads, 0),
		Processor:      envOr(envProcessor, ""),
	}

	if cfg.DocumentPrefix == "" && cfg.QueryPrefix == "" {
		cfg.DocumentPrefix, cfg.QueryPrefix = DefaultPrefixes(cfg.ModelName)
	}

	for _, fn := range overrides {
		fn(&cfg)
	}
	return cfg, nil
}

// DefaultPrefixes returns task prefixes for known embedding models.
// Unknown models get empty prefixes (raw text).
func DefaultPrefixes(modelName string) (doc, query string) {
	name := strings.ToLower(modelName)
	switch {
	case strings.Contains(name, "nomic-embed-text"):
		return "search_document: ", "search_query: "
	default:
		return "", ""
	}
}

func defaultModelFile(modelName string) string {
	switch strings.ToLower(modelName) {
	case "", "nomic-embed-text-v1.5", "nomic-embed-text":
		return DefaultModelFile
	default:
		// Allow MAGPIE_MODEL to be a stem; callers should set MAGPIE_MODEL_FILE / URL.
		if strings.HasSuffix(strings.ToLower(modelName), ".gguf") {
			return modelName
		}
		return modelName + ".gguf"
	}
}

func defaultModelURL(modelName string) string {
	switch strings.ToLower(modelName) {
	case "", "nomic-embed-text-v1.5", "nomic-embed-text":
		return DefaultModelURL
	default:
		return ""
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	v := os.Getenv(key)
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return fallback
	}
	return n
}
