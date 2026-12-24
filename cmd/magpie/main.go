package main

import (
	"os"

	"github.com/aidanlsb/magpie/internal/cli"
)

func main() {
	os.Exit(cli.Run(os.Args[1:]))
}
