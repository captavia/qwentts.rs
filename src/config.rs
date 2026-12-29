//! TOML configuration persistence and JSON history storage.
//!
//! Configuration path resolution priority:
//! 1. Explicit `--config <PATH>` CLI flag
//! 2. `QWENTTS_CONFIG` environment variable (if non-empty)
//! 3. Portable `./qwentts-rs.toml` (only if the file already exists)
//! 4. Portable `<exe_dir>/qwentts-rs.toml` (only if the file already exists)
//! 5. OS standard user config directory:
//!    - Windows: `%APPDATA%\qwentts-rs\config.toml` (fallback `%USERPROFILE%\.config\qwentts-rs\config.toml`)
//!    - Unix: `$XDG_CONFIG_HOME/qwentts-rs/config.toml` (fallback `$HOME/.config/qwentts-rs/config.toml`)
//! 6. Fallback `./qwentts-rs.toml`

use crate::pipeline::{PerfStats, SamplingParams};
use crate::ref_store::DEFAULT_REF_DIR;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const CONFIG_VERSION: u32 = 1;
pub const PORTABLE_CONFIG_NAME: &str = "qwentts-rs.toml";
pub const MAX_HISTORY_RECORDS: usize = 500;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub version: u32,
    pub paths: PathsConfig,
    pub device: DeviceConfig,
    pub sampling: SamplingConfig,
    pub tui: TuiPrefs,
    pub server: ServerPrefs,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            version: CONFIG_VERSION,
            paths: PathsConfig::default(),
            device: DeviceConfig::default(),
            sampling: SamplingConfig::default(),
            tui: TuiPrefs::default(),
            server: ServerPrefs::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    pub model: Option<PathBuf>,
    pub codec: Option<PathBuf>,
    pub ref_dir: PathBuf,
    pub out_dir: PathBuf,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            model: None,
            codec: None,
            ref_dir: PathBuf::from(DEFAULT_REF_DIR),
            out_dir: PathBuf::from("./out"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceConfig {
    pub index: usize,
    pub max_seq_len: usize,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            index: 0,
            max_seq_len: 4096,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingConfig {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
    pub random_seed: bool,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            max_new_tokens: 2048,
            seed: 42,
            random_seed: false,
        }
    }
}

impl SamplingConfig {
    pub fn to_sampling_params(&self) -> SamplingParams {
        SamplingParams {
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            subtalker_do_sample: self.do_sample,
            subtalker_temperature: self.temperature,
            subtalker_top_k: self.top_k,
            subtalker_top_p: self.top_p,
            seed: self.seed,
            max_new_tokens: self.max_new_tokens.clamp(1, 2048),
        }
    }

    pub fn apply_sampling_params(&mut self, sp: &SamplingParams) {
        self.do_sample = sp.do_sample;
        self.temperature = sp.temperature;
        self.top_k = sp.top_k;
        self.top_p = sp.top_p;
        self.repetition_penalty = sp.repetition_penalty;
        self.max_new_tokens = sp.max_new_tokens.clamp(1, 2048);
        self.seed = sp.seed;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TuiPrefs {
    pub voice: String,
    pub lang: String,
    pub auto_play: bool,
    pub auto_start_server: bool,
}

impl Default for TuiPrefs {
    fn default() -> Self {
        Self {
            voice: String::new(),
            lang: "auto".to_string(),
            auto_play: false,
            auto_start_server: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerPrefs {
    pub host: String,
    pub port: u16,
    pub default_voice: Option<String>,
    pub api_key: Option<String>,
    pub stream_chunk_frames: usize,
}

impl Default for ServerPrefs {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8080,
            default_voice: None,
            api_key: None,
            stream_chunk_frames: 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSource {
    ExplicitFlag,
    EnvVar,
    PortableCwd,
    PortableExeDir,
    UserConfigDir,
    FallbackCwd,
}

#[derive(Debug, Clone)]
pub struct ConfigLocation {
    pub path: PathBuf,
    pub source: ConfigSource,
}

impl ConfigLocation {
    pub fn label(&self) -> &'static str {
        match self.source {
            ConfigSource::ExplicitFlag => "CLI",
            ConfigSource::EnvVar => "Env",
            ConfigSource::PortableCwd | ConfigSource::PortableExeDir | ConfigSource::FallbackCwd => {
                "Portable"
            }
            ConfigSource::UserConfigDir => "User",
        }
    }
}

pub fn portable_cwd_config_path() -> PathBuf {
    PathBuf::from(PORTABLE_CONFIG_NAME)
}

fn user_config_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(appdata).join("qwentts-rs").join("config.toml"));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(profile)
                    .join(".config")
                    .join("qwentts-rs")
                    .join("config.toml"),
            );
        }
        None
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("qwentts-rs").join("config.toml"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(home)
                    .join(".config")
                    .join("qwentts-rs")
                    .join("config.toml"),
            );
        }
        None
    }
}

fn resolve_config_path_inner(
    explicit: Option<&Path>,
    env_override: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    user_path: Option<PathBuf>,
) -> ConfigLocation {
    if let Some(p) = explicit {
        return ConfigLocation {
            path: p.to_path_buf(),
            source: ConfigSource::ExplicitFlag,
        };
    }
    if let Some(p) = env_override {
        return ConfigLocation {
            path: p.to_path_buf(),
            source: ConfigSource::EnvVar,
        };
    }
    let cwd_portable = cwd
        .map(|d| d.join(PORTABLE_CONFIG_NAME))
        .unwrap_or_else(portable_cwd_config_path);
    if cwd_portable.is_file() {
        return ConfigLocation {
            path: cwd_portable,
            source: ConfigSource::PortableCwd,
        };
    }
    if let Some(ed) = exe_dir {
        let exe_portable = ed.join(PORTABLE_CONFIG_NAME);
        if exe_portable.is_file() {
            return ConfigLocation {
                path: exe_portable,
                source: ConfigSource::PortableExeDir,
            };
        }
    }
    if let Some(up) = user_path {
        return ConfigLocation {
            path: up,
            source: ConfigSource::UserConfigDir,
        };
    }
    ConfigLocation {
        path: portable_cwd_config_path(),
        source: ConfigSource::FallbackCwd,
    }
}

pub fn resolve_config_path(explicit: Option<&Path>) -> ConfigLocation {
    let env_path = std::env::var_os("QWENTTS_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    resolve_config_path_inner(
        explicit,
        env_path.as_deref(),
        cwd.as_deref(),
        exe_dir.as_deref(),
        user_config_path(),
    )
}

/// Loads the TOML config file. Returns `(config, location, existed)`.
/// If the file does not exist, returns defaults with `existed = false`.
/// If the file exists but fails to read or parse, returns an error with path context.
pub fn load_config(explicit: Option<&Path>) -> Result<(AppConfig, ConfigLocation, bool)> {
    let loc = resolve_config_path(explicit);
    if !loc.path.exists() {
        return Ok((AppConfig::default(), loc, false));
    }
    let raw = fs::read_to_string(&loc.path)
        .with_context(|| format!("failed to read config file {}", loc.path.display()))?;
    let cfg: AppConfig = toml::from_str(&raw)
        .with_context(|| format!("failed to parse TOML config file {}", loc.path.display()))?;
    Ok((cfg, loc, true))
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp_path = {
        let mut s = path.as_os_str().to_os_string();
        s.push(".tmp");
        PathBuf::from(s)
    };
    fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
    if fs::rename(&tmp_path, path).is_err() {
        // Fallback for filesystems/platforms where rename over existing file fails.
        let write_res = fs::write(path, bytes)
            .with_context(|| format!("failed to write file {}", path.display()));
        let _ = fs::remove_file(&tmp_path);
        write_res?;
    }
    Ok(())
}

pub fn save_config(path: &Path, cfg: &AppConfig) -> Result<()> {
    let body = toml::to_string_pretty(cfg)
        .with_context(|| format!("failed to serialize config for {}", path.display()))?;
    let content = format!("# qwentts-rs configuration\n{body}");
    atomic_write(path, content.as_bytes())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedPerfStats {
    pub prompt_build_ms: f64,
    pub prefill_ms: f64,
    pub talker_decode_ms: f64,
    pub code_predictor_ms: f64,
    pub codec_decode_ms: f64,
    pub total_ms: f64,
    pub n_frames: usize,
    pub audio_sec: f64,
    pub rtf: f64,
}

impl From<&PerfStats> for SavedPerfStats {
    fn from(s: &PerfStats) -> Self {
        Self {
            prompt_build_ms: s.prompt_build_ms,
            prefill_ms: s.prefill_ms,
            talker_decode_ms: s.talker_decode_ms,
            code_predictor_ms: s.code_predictor_ms,
            codec_decode_ms: s.codec_decode_ms,
            total_ms: s.total_ms,
            n_frames: s.n_frames,
            audio_sec: s.audio_sec,
            rtf: s.rtf,
        }
    }
}

impl From<SavedPerfStats> for PerfStats {
    fn from(s: SavedPerfStats) -> Self {
        Self {
            prompt_build_ms: s.prompt_build_ms,
            prefill_ms: s.prefill_ms,
            talker_decode_ms: s.talker_decode_ms,
            code_predictor_ms: s.code_predictor_ms,
            codec_decode_ms: s.codec_decode_ms,
            total_ms: s.total_ms,
            n_frames: s.n_frames,
            audio_sec: s.audio_sec,
            rtf: s.rtf,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub id: usize,
    pub timestamp: String,
    pub voice: String,
    pub lang: String,
    pub text: String,
    pub out_path: PathBuf,
    pub stats: SavedPerfStats,
}

pub fn history_path_for(config_path: &Path) -> PathBuf {
    let dir = config_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = config_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("config");
    if stem == "config" {
        dir.join("history.json")
    } else {
        dir.join(format!("{stem}.history.json"))
    }
}

pub fn load_history(path: &Path) -> Vec<HistoryRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<HistoryRecord>>(&raw).unwrap_or_default()
}

pub fn save_history(path: &Path, records: &[HistoryRecord]) -> Result<()> {
    let slice = if records.len() > MAX_HISTORY_RECORDS {
        &records[records.len() - MAX_HISTORY_RECORDS..]
    } else {
        records
    };
    let json = serde_json::to_vec_pretty(slice)
        .with_context(|| format!("failed to serialize history for {}", path.display()))?;
    atomic_write(path, &json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("qwentts_rs_cfg_test_{tag}_{nanos}"))
    }

    #[test]
    fn toml_roundtrip_full_and_partial() {
        let dir = temp_dir("roundtrip");
        let cfg_path = dir.join("config.toml");

        let mut cfg = AppConfig::default();
        cfg.paths.model = Some(PathBuf::from("/models/talker.gguf"));
        cfg.paths.codec = Some(PathBuf::from("/models/codec.gguf"));
        cfg.paths.ref_dir = PathBuf::from("./my_refs");
        cfg.paths.out_dir = PathBuf::from("./my_out");
        cfg.device.index = 1;
        cfg.device.max_seq_len = 2048;
        cfg.sampling.do_sample = false;
        cfg.sampling.temperature = 0.7;
        cfg.sampling.top_k = 30;
        cfg.sampling.top_p = 0.9;
        cfg.sampling.repetition_penalty = 1.1;
        cfg.sampling.max_new_tokens = 1024;
        cfg.sampling.seed = 12345;
        cfg.sampling.random_seed = true;
        cfg.tui.voice = "vertin".to_string();
        cfg.tui.lang = "Chinese".to_string();
        cfg.tui.auto_play = true;
        cfg.tui.auto_start_server = true;
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = 9090;
        cfg.server.default_voice = Some("vertin".to_string());
        cfg.server.api_key = Some("secret".to_string());
        cfg.server.stream_chunk_frames = 12;

        save_config(&cfg_path, &cfg).unwrap();
        let (loaded, loc, existed) = load_config(Some(&cfg_path)).unwrap();
        assert!(existed);
        assert_eq!(loc.source, ConfigSource::ExplicitFlag);
        assert_eq!(loaded.paths.model, cfg.paths.model);
        assert_eq!(loaded.paths.codec, cfg.paths.codec);
        assert_eq!(loaded.paths.ref_dir, cfg.paths.ref_dir);
        assert_eq!(loaded.device.index, 1);
        assert_eq!(loaded.device.max_seq_len, 2048);
        assert!(!loaded.sampling.do_sample);
        assert!((loaded.sampling.temperature - 0.7).abs() < 1e-6);
        assert_eq!(loaded.sampling.seed, 12345);
        assert!(loaded.sampling.random_seed);
        assert_eq!(loaded.tui.voice, "vertin");
        assert!(loaded.tui.auto_play);
        assert!(loaded.tui.auto_start_server);
        assert_eq!(loaded.server.port, 9090);
        assert_eq!(loaded.server.api_key.as_deref(), Some("secret"));
        assert_eq!(loaded.server.stream_chunk_frames, 12);

        // Partial hand-edited TOML keeps defaults for omitted fields.
        let partial_path = dir.join("partial.toml");
        fs::write(
            &partial_path,
            "[paths]\nmodel = \"talker.gguf\"\n[server]\nport = 8123\n",
        )
        .unwrap();
        let (partial, _, existed) = load_config(Some(&partial_path)).unwrap();
        assert!(existed);
        assert_eq!(partial.paths.model, Some(PathBuf::from("talker.gguf")));
        assert_eq!(partial.paths.codec, None);
        assert_eq!(partial.paths.ref_dir, PathBuf::from(DEFAULT_REF_DIR));
        assert_eq!(partial.server.port, 8123);
        assert_eq!(partial.server.host, "0.0.0.0");
        assert_eq!(partial.sampling.seed, 42);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_path_resolution_priority() {
        let dir = temp_dir("priority");
        let cwd_dir = dir.join("cwd");
        let exe_dir = dir.join("exe");
        fs::create_dir_all(&cwd_dir).unwrap();
        fs::create_dir_all(&exe_dir).unwrap();
        let user_cfg = dir.join("user").join("config.toml");
        let explicit_cfg = dir.join("explicit.toml");
        let env_cfg = dir.join("env.toml");

        // 1. Explicit beats everything
        let loc = resolve_config_path_inner(
            Some(&explicit_cfg),
            Some(&env_cfg),
            Some(&cwd_dir),
            Some(&exe_dir),
            Some(user_cfg.clone()),
        );
        assert_eq!(loc.source, ConfigSource::ExplicitFlag);
        assert_eq!(loc.path, explicit_cfg);

        // 2. Env beats portable and user
        let loc = resolve_config_path_inner(
            None,
            Some(&env_cfg),
            Some(&cwd_dir),
            Some(&exe_dir),
            Some(user_cfg.clone()),
        );
        assert_eq!(loc.source, ConfigSource::EnvVar);
        assert_eq!(loc.path, env_cfg);

        // 3. No portable files yet -> user config dir
        let loc = resolve_config_path_inner(
            None,
            None,
            Some(&cwd_dir),
            Some(&exe_dir),
            Some(user_cfg.clone()),
        );
        assert_eq!(loc.source, ConfigSource::UserConfigDir);
        assert_eq!(loc.path, user_cfg);

        // 4. Exe portable file beats user config dir
        let exe_portable = exe_dir.join(PORTABLE_CONFIG_NAME);
        fs::write(&exe_portable, "").unwrap();
        let loc = resolve_config_path_inner(
            None,
            None,
            Some(&cwd_dir),
            Some(&exe_dir),
            Some(user_cfg.clone()),
        );
        assert_eq!(loc.source, ConfigSource::PortableExeDir);
        assert_eq!(loc.path, exe_portable);

        // 5. CWD portable file beats exe portable
        let cwd_portable = cwd_dir.join(PORTABLE_CONFIG_NAME);
        fs::write(&cwd_portable, "").unwrap();
        let loc = resolve_config_path_inner(
            None,
            None,
            Some(&cwd_dir),
            Some(&exe_dir),
            Some(user_cfg),
        );
        assert_eq!(loc.source, ConfigSource::PortableCwd);
        assert_eq!(loc.path, cwd_portable);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_path_and_truncation() {
        assert_eq!(
            history_path_for(Path::new("/home/u/.config/qwentts-rs/config.toml")),
            PathBuf::from("/home/u/.config/qwentts-rs/history.json")
        );
        assert_eq!(
            history_path_for(Path::new("./qwentts-rs.toml")),
            PathBuf::from("./qwentts-rs.history.json")
        );

        let dir = temp_dir("history");
        let hpath = dir.join("history.json");
        let records: Vec<HistoryRecord> = (1..=MAX_HISTORY_RECORDS + 25)
            .map(|id| HistoryRecord {
                id,
                timestamp: "12:00:00".to_string(),
                voice: "v1".to_string(),
                lang: "auto".to_string(),
                text: format!("msg {id}"),
                out_path: PathBuf::from(format!("out/{id}.wav")),
                stats: SavedPerfStats::default(),
            })
            .collect();
        save_history(&hpath, &records).unwrap();
        let loaded = load_history(&hpath);
        assert_eq!(loaded.len(), MAX_HISTORY_RECORDS);
        assert_eq!(loaded[0].id, 26);
        assert_eq!(loaded.last().unwrap().id, MAX_HISTORY_RECORDS + 25);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_toml_returns_error_with_path() {
        let dir = temp_dir("bad_toml");
        fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("broken.toml");
        fs::write(&bad, "not = [valid toml").unwrap();
        let err = load_config(Some(&bad)).unwrap_err().to_string();
        assert!(err.contains("broken.toml"), "unexpected error: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
