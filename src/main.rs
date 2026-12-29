use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use qwentts_rs::cli::{run_add_ref, run_synth, AddRefArgs, SynthArgs};
use qwentts_rs::config::load_config;
use qwentts_rs::server::{run_server, ServerArgs};
use qwentts_rs::tui::{run_tui, TuiArgs};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "qwentts-rs",
    about = "Pure Rust + cudarc + nvcc implementation of Qwen3-TTS 12 Hz (launches TUI by default)"
)]
struct Cli {
    /// Path to TOML config file (overrides QWENTTS_CONFIG and default search paths)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(flatten)]
    tui: TuiArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Synthesize speech from text to a 24 kHz mono WAV file
    Synth(SynthArgs),
    /// Extract .spk/.rvq/.txt voice preset from a reference WAV file
    AddRef(AddRefArgs),
    /// Run OpenAI-compatible HTTP TTS server
    Serve(ServerArgs),
    /// Run interactive terminal UI (default when no subcommand is given)
    Tui(TuiArgs),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.command.is_some() && cli.tui.has_overrides() {
        bail!("TUI flags must be passed either without a subcommand or after `tui`");
    }
    let (app_cfg, cfg_loc, cfg_existed) = load_config(cli.config.as_deref())?;
    match cli.command {
        None => run_tui(cli.tui, app_cfg, cfg_loc, cfg_existed),
        Some(Commands::Tui(args)) => run_tui(args, app_cfg, cfg_loc, cfg_existed),
        Some(Commands::Synth(args)) => run_synth(args, &app_cfg),
        Some(Commands::AddRef(args)) => run_add_ref(args, &app_cfg),
        Some(Commands::Serve(args)) => run_server(args.resolve(&app_cfg)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_default_tui_and_subcommands_parse() {
        // 1. Bare invocation -> TUI default
        let c = Cli::try_parse_from(["qwentts-rs"]).unwrap();
        assert!(c.command.is_none());
        assert!(c.config.is_none());
        assert!(!c.tui.has_overrides());

        // 2. Top-level TUI args pass through
        let c = Cli::try_parse_from(["qwentts-rs", "-m", "a.gguf", "-c", "b.gguf", "--device", "1"])
            .unwrap();
        assert!(c.command.is_none());
        assert_eq!(c.tui.model, Some(PathBuf::from("a.gguf")));
        assert_eq!(c.tui.codec, Some(PathBuf::from("b.gguf")));
        assert_eq!(c.tui.device, Some(1));
        assert!(c.tui.has_overrides());

        // 3. Explicit --config with default TUI
        let c = Cli::try_parse_from(["qwentts-rs", "--config", "c.toml"]).unwrap();
        assert!(c.command.is_none());
        assert_eq!(c.config, Some(PathBuf::from("c.toml")));

        // 4. --config before subcommand
        let c = Cli::try_parse_from(["qwentts-rs", "--config", "c.toml", "synth", "-t", "hi"])
            .unwrap();
        assert_eq!(c.config, Some(PathBuf::from("c.toml")));
        assert!(matches!(c.command, Some(Commands::Synth(_))));

        // 5. --config after subcommand
        let c = Cli::try_parse_from(["qwentts-rs", "synth", "--config", "c.toml", "-t", "hi"])
            .unwrap();
        assert_eq!(c.config, Some(PathBuf::from("c.toml")));
        assert!(matches!(c.command, Some(Commands::Synth(_))));

        // 6. Explicit tui alias
        let c = Cli::try_parse_from(["qwentts-rs", "tui", "-m", "a.gguf"]).unwrap();
        match c.command {
            Some(Commands::Tui(args)) => assert_eq!(args.model, Some(PathBuf::from("a.gguf"))),
            _ => panic!("expected Tui subcommand"),
        }

        // 7. add-ref without -m/-c (relies on config fallback)
        let c = Cli::try_parse_from([
            "qwentts-rs",
            "add-ref",
            "-n",
            "v1",
            "-a",
            "a.wav",
            "-t",
            "hi",
        ])
        .unwrap();
        match c.command {
            Some(Commands::AddRef(args)) => {
                assert!(args.model.is_none());
                assert!(args.codec.is_none());
                assert_eq!(args.name, "v1");
            }
            _ => panic!("expected AddRef subcommand"),
        }

        // 8. serve without -m/-c (relies on config fallback)
        let c = Cli::try_parse_from(["qwentts-rs", "serve", "--port", "9000"]).unwrap();
        match c.command {
            Some(Commands::Serve(args)) => {
                assert!(args.model.is_none());
                assert!(args.codec.is_none());
                assert_eq!(args.port, Some(9000));
            }
            _ => panic!("expected Serve subcommand"),
        }
    }
}
