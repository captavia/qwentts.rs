use anyhow::Result;
use clap::{Parser, Subcommand};
use qwentts_rs::cli::{run_synth, SynthArgs};
use qwentts_rs::server::{run_server, ServerConfig};
use qwentts_rs::tui::{run_tui, TuiConfig};

#[derive(Debug, Parser)]
#[command(
    name = "qwentts-rs",
    about = "Pure Rust + cudarc + nvcc implementation of Qwen3-TTS 12 Hz"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Synthesize speech from text to a 24 kHz mono WAV file
    Synth(SynthArgs),
    /// Run OpenAI-compatible HTTP TTS server (reserved for Stage 2)
    Serve(ServerConfig),
    /// Run interactive terminal UI (reserved for Stage 2)
    Tui(TuiConfig),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Synth(args) => run_synth(args),
        Commands::Serve(cfg) => run_server(cfg),
        Commands::Tui(cfg) => run_tui(cfg),
    }
}
