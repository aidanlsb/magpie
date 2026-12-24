package version

import "runtime"

// Version is the Magpie release string. Override at link time with:
//
//	-ldflags "-X github.com/aidanlsb/magpie/internal/version.Version=v1.0.0"
var Version = "0.1.0-dev"

// Commit is an optional git SHA injected at build time.
var Commit = ""

// BuildInfo returns a single-line version summary.
func BuildInfo() string {
	s := "magpie " + Version
	if Commit != "" {
		s += " (" + Commit + ")"
	}
	s += " " + runtime.Version() + " " + runtime.GOOS + "/" + runtime.GOARCH
	return s
}
