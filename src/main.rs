use anyhow::Result;
use clap::{Parser, Subcommand};
use qwentts_rs::cli::{run_add_ref, run_synth, AddRefArgs, SynthArgs};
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
    /// Extract .spk/.rvq/.txt voice preset from a reference WAV file
    AddRef(AddRefArgs),
    /// Run OpenAI-compatible HTTP TTS server (reserved for Stage 2)
    Serve(ServerConfig),
    /// Run interactive terminal UI
    Tui(TuiConfig),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Synth(args) => run_synth(args),
        Commands::AddRef(args) => run_add_ref(args),
        Commands::Serve(cfg) => run_server(cfg),
        Commands::Tui(cfg) => run_tui(cfg),
    }
}
