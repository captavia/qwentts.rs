//! Reserved TUI frontend module (Stage 2).
//!
//! Designed to wrap [`crate::TtsEngine`] with an interactive terminal UI
//! (`ratatui` + `crossterm`) subscribing to [`crate::SynthesizeEvent`].

use anyhow::{bail, Result};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Clone, Args)]
pub struct TuiConfig {
    /// Path to talker GGUF model
    #[arg(short, long)]
    pub model: PathBuf,

    /// Path to 12 Hz codec GGUF model
    #[arg(short, long)]
    pub codec: PathBuf,

    /// Optional directory containing voice presets (.spk / .rvq / .txt)
    #[arg(long)]
    pub voices_dir: Option<PathBuf>,
}

pub fn run_tui(cfg: TuiConfig) -> Result<()> {
    bail!(
        "TUI frontend is reserved for Stage 2 (model={}, codec={}). \
         Use `qwentts-rs synth` in Stage 1.",
        cfg.model.display(),
        cfg.codec.display()
    )
}
