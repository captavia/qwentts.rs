//! Reserved HTTP server module (Stage 2).
//!
//! Designed to mount an OpenAI-compatible speech API (`axum`) on top of
//! [`crate::TtsEngine`]:
//! - `GET  /health`
//! - `GET  /v1/voices`
//! - `POST /v1/audio/speech` (WAV / PCM streaming)

use anyhow::{bail, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Args)]
pub struct ServerConfig {
    /// Path to talker GGUF model
    #[arg(short, long)]
    pub model: PathBuf,

    /// Path to 12 Hz codec GGUF model
    #[arg(short, long)]
    pub codec: PathBuf,

    /// Bind host address
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,

    /// Bind TCP port
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Optional directory containing voice presets (.spk / .rvq / .txt)
    #[arg(long)]
    pub voices_dir: Option<PathBuf>,
}

/// OpenAI-compatible `POST /v1/audio/speech` request DTO.
#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: Option<String>,
    pub speed: Option<f32>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub language: Option<String>,
}

/// Voice preset entry returned by `GET /v1/voices`.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceInfo {
    pub name: String,
    pub has_spk: bool,
    pub has_rvq: bool,
    pub has_ref_text: bool,
}

pub fn run_server(cfg: ServerConfig) -> Result<()> {
    bail!(
        "HTTP server frontend is reserved for Stage 2 (target bind {}:{}, model={}, codec={}). \
         Planned endpoints: GET /health, GET /v1/voices, POST /v1/audio/speech. \
         Use `qwentts-rs synth` in Stage 1.",
        cfg.host,
        cfg.port,
        cfg.model.display(),
        cfg.codec.display()
    )
}
