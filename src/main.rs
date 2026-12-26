use anyhow::Result;
use clap::Parser;

fn main() {
    if let Err(err) = try_main() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn try_main() -> Result<()> {
    init_tracing();
    let cli = magpie::cli::Cli::parse();
    magpie::cli::run(cli)
}

fn init_tracing() {
    // `llama-cpp-2` is the tracing target used by llama-cpp-2's log bridge for
    // both llama.cpp and ggml messages. Keep it at error by default so embed /
    // setup / serve stay quiet; override with RUST_LOG (e.g. llama-cpp-2=debug).
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,llama-cpp-2=error"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .compact()
        .init();
}
