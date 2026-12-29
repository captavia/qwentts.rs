//! TUI state model, reusable UTF-8 text input, modal state machine, and config/history sync.

use crate::config::{
    history_path_for, load_history, portable_cwd_config_path, save_config, save_history,
    AppConfig, ConfigLocation, ConfigSource, HistoryRecord, SamplingConfig, SavedPerfStats,
    ServerPrefs,
};
use crate::gguf::{inspect_gguf_kind, scan_gguf_dir, GgufKind};
use crate::pipeline::SamplingParams;
use crate::ref_store::{scan_ref_dir, VoicePreset};
use crate::server::{EmbeddedServerHandle, ServerMeta, ServerRequestLog, ServerStatusSnapshot};
use crate::tui::playback::{play_wav_best_effort, read_host_rss_bytes};
use crate::tui::worker::JobRecord;
use crate::tui::TuiArgs;
use ratatui::layout::Rect;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) const LANGS: [&str; 3] = ["auto", "Chinese", "English"];
pub(crate) const PATH_ROW_COUNT: usize = 6;
pub(crate) const CFG_ROW_COUNT: usize = 9;
pub(crate) const SERVER_CFG_ROW_COUNT: usize = 6;
pub(crate) const MAX_SERVER_LOGS: usize = 100;

pub(crate) fn fallback_sampling() -> SamplingParams {
    SamplingParams {
        do_sample: true,
        temperature: 0.9,
        top_k: 50,
        top_p: 1.0,
        repetition_penalty: 1.05,
        subtalker_do_sample: true,
        subtalker_temperature: 0.9,
        subtalker_top_k: 50,
        subtalker_top_p: 1.0,
        seed: 42,
        max_new_tokens: 2048,
    }
}

pub(crate) fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

pub(crate) fn format_mib(bytes: usize) -> String {
    format!("{:.0} MiB", (bytes as f64) / (1024.0 * 1024.0))
}

pub(crate) fn format_size_short(bytes: u64) -> String {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    if mib >= 1024.0 {
        format!("{:.1} GiB", mib / 1024.0)
    } else {
        format!("{:.0} MiB", mib)
    }
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{out}...")
    } else {
        out
    }
}

pub(crate) fn short_path_display(p: &Path, max_chars: usize) -> String {
    let s = p.display().to_string();
    let count = s.chars().count();
    if count <= max_chars || max_chars <= 4 {
        return s;
    }
    let tail: String = s.chars().skip(count - (max_chars - 3)).collect();
    format!("...{tail}")
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TextInput {
    pub buf: String,
    pub cursor: usize,
}

impl TextInput {
    pub fn with_text(s: impl Into<String>) -> Self {
        let buf = s.into();
        let cursor = buf.chars().count();
        Self { buf, cursor }
    }

    pub fn char_len(&self) -> usize {
        self.buf.chars().count()
    }

    pub fn byte_idx(&self, char_idx: usize) -> usize {
        if char_idx == 0 {
            return 0;
        }
        self.buf
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.buf.len())
    }

    pub fn set_text(&mut self, s: impl Into<String>) {
        self.buf = s.into();
        self.cursor = self.char_len();
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
    }

    pub fn move_left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        self.cursor = (self.cursor + 1).min(self.char_len());
    }

    pub fn home(&mut self) {
        self.cursor = 0;
    }

    pub fn end(&mut self) {
        self.cursor = self.char_len();
    }

    pub fn insert_char(&mut self, c: char) {
        let len = self.char_len();
        if self.cursor > len {
            self.cursor = len;
        }
        let b = self.byte_idx(self.cursor);
        self.buf.insert(b, c);
        self.cursor += 1;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let len = self.char_len();
        if self.cursor > len {
            self.cursor = len;
        }
        let start = self.byte_idx(self.cursor - 1);
        let end = self.byte_idx(self.cursor);
        self.buf.replace_range(start..end, "");
        self.cursor -= 1;
    }

    pub fn delete(&mut self) {
        let len = self.char_len();
        if self.cursor >= len {
            return;
        }
        let start = self.byte_idx(self.cursor);
        let end = self.byte_idx(self.cursor + 1);
        self.buf.replace_range(start..end, "");
    }

    pub fn delete_prev_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.buf.chars().collect();
        let mut target = self.cursor.min(chars.len());
        while target > 0 && chars[target - 1].is_whitespace() {
            target -= 1;
        }
        while target > 0 && !chars[target - 1].is_whitespace() {
            target -= 1;
        }
        let start = self.byte_idx(target);
        let end = self.byte_idx(self.cursor.min(chars.len()));
        self.buf.replace_range(start..end, "");
        self.cursor = target;
    }

    pub fn clear_to_start(&mut self) {
        if self.cursor == 0 {
            self.buf.clear();
            return;
        }
        let end = self.byte_idx(self.cursor);
        self.buf.replace_range(0..end, "");
        self.cursor = 0;
    }

    pub fn clear_to_end(&mut self) {
        let start = self.byte_idx(self.cursor);
        self.buf.truncate(start);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tab {
    Overview,
    History,
    Server,
    Settings,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EngineState {
    Unconfigured,
    Loading,
    Ready,
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingsFocus {
    Paths,
    Sampling,
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveStage {
    pub phase: String,
    pub text: String,
    pub voice: String,
    pub lang: String,
    pub t_ctx: usize,
    pub frames: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct AddRefModal {
    pub name: TextInput,
    pub wav_path: TextInput,
    pub transcript: TextInput,
    pub focus: usize, // 0 = name, 1 = wav_path, 2 = transcript
    pub error: Option<String>,
}

impl AddRefModal {
    pub fn new() -> Self {
        Self {
            name: TextInput::default(),
            wav_path: TextInput::default(),
            transcript: TextInput::default(),
            focus: 0,
            error: None,
        }
    }

    pub fn active_input_mut(&mut self) -> &mut TextInput {
        match self.focus {
            0 => &mut self.name,
            1 => &mut self.wav_path,
            _ => &mut self.transcript,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilePickerFilter {
    GgufTalker,
    GgufCodec,
    Wav,
}

#[derive(Debug, Clone)]
pub(crate) enum FilePickerTarget {
    TalkerModel,
    CodecModel,
    AddRefWav(Box<AddRefModal>),
}

#[derive(Debug, Clone)]
pub(crate) struct PickerEntry {
    pub label: String,
    pub tag: String,
    pub path: PathBuf,
    pub is_dir: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct FilePickerModal {
    pub target: FilePickerTarget,
    pub filter: FilePickerFilter,
    pub dir: PathBuf,
    pub entries: Vec<PickerEntry>,
    pub idx: usize,
    pub scroll: usize,
    pub manual_mode: bool,
    pub manual_input: TextInput,
    pub error: Option<String>,
}

impl FilePickerModal {
    pub fn new(target: FilePickerTarget, filter: FilePickerFilter, start_dir: PathBuf) -> Self {
        let dir = if start_dir.is_dir() {
            start_dir
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        };
        let mut m = Self {
            target,
            filter,
            dir: dir.clone(),
            entries: Vec::new(),
            idx: 0,
            scroll: 0,
            manual_mode: false,
            manual_input: TextInput::with_text(dir.display().to_string()),
            error: None,
        };
        m.reload_entries();
        m
    }

    pub fn title(&self) -> &'static str {
        match self.filter {
            FilePickerFilter::GgufTalker => "SELECT TALKER GGUF",
            FilePickerFilter::GgufCodec => "SELECT CODEC GGUF",
            FilePickerFilter::Wav => "SELECT REFERENCE WAV",
        }
    }

    pub fn reload_entries(&mut self) {
        self.error = None;
        self.entries.clear();
        if let Some(parent) = self.dir.parent() {
            self.entries.push(PickerEntry {
                label: "../".to_string(),
                tag: "[UP]".to_string(),
                path: parent.to_path_buf(),
                is_dir: true,
            });
        }
        let mut dirs: Vec<PickerEntry> = Vec::new();
        let mut files: Vec<(u8, PickerEntry)> = Vec::new();

        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if path.is_dir() {
                    dirs.push(PickerEntry {
                        label: format!("{name}/"),
                        tag: "[DIR]".to_string(),
                        path,
                        is_dir: true,
                    });
                } else if path.is_file() {
                    let ext = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    match self.filter {
                        FilePickerFilter::GgufTalker | FilePickerFilter::GgufCodec => {
                            if ext != "gguf" {
                                continue;
                            }
                            let kind = inspect_gguf_kind(&path).ok();
                            let (rank, tag) = match (&kind, self.filter) {
                                (Some(GgufKind::Talker { .. }), FilePickerFilter::GgufTalker) => {
                                    (0u8, format!("[{}] {}", kind.as_ref().unwrap().short_label(), format_size_short(size)))
                                }
                                (Some(GgufKind::Codec), FilePickerFilter::GgufCodec) => {
                                    (0u8, format!("[Codec] {}", format_size_short(size)))
                                }
                                (Some(k), _) => {
                                    (1u8, format!("[{}] {}", k.short_label(), format_size_short(size)))
                                }
                                (None, _) => (2u8, format!("[GGUF?] {}", format_size_short(size))),
                            };
                            files.push((
                                rank,
                                PickerEntry {
                                    label: name,
                                    tag,
                                    path,
                                    is_dir: false,
                                },
                            ));
                        }
                        FilePickerFilter::Wav => {
                            if ext != "wav" {
                                continue;
                            }
                            files.push((
                                0u8,
                                PickerEntry {
                                    label: name,
                                    tag: format!("[WAV] {}", format_size_short(size)),
                                    path,
                                    is_dir: false,
                                },
                            ));
                        }
                    }
                }
            }
        } else {
            self.error = Some(format!("Cannot read directory {}", self.dir.display()));
        }

        dirs.sort_by(|a, b| a.label.cmp(&b.label));
        files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.label.cmp(&b.1.label)));
        self.entries.extend(dirs);
        self.entries.extend(files.into_iter().map(|(_, e)| e));
        self.idx = self.idx.min(self.entries.len().saturating_sub(1));
        self.scroll = 0;
    }

    pub fn move_sel(&mut self, delta: isize) {
        if self.entries.is_empty() {
            return;
        }
        let next = (self.idx as isize + delta).rem_euclid(self.entries.len() as isize);
        self.idx = next as usize;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EditFieldKind {
    RefDir,
    OutDir,
    SeedValue,
    ServerHost,
    ServerPort,
    ServerDefaultVoice,
    ServerApiKey,
}

impl EditFieldKind {
    pub fn title(self) -> &'static str {
        match self {
            Self::RefDir => "EDIT REF DIR",
            Self::OutDir => "EDIT OUT DIR",
            Self::SeedValue => "EDIT SEED VALUE (u64)",
            Self::ServerHost => "EDIT SERVER HOST",
            Self::ServerPort => "EDIT SERVER PORT (1-65535)",
            Self::ServerDefaultVoice => "EDIT DEFAULT VOICE (empty = none)",
            Self::ServerApiKey => "EDIT API KEY (empty = disable auth)",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct EditFieldModal {
    pub kind: EditFieldKind,
    pub input: TextInput,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum ConfirmModal {
    DeleteVoice {
        name: String,
    },
    DeleteHistory {
        idx: usize,
        file_exists: bool,
        path: PathBuf,
    },
    ClearHistory,
}

#[derive(Debug, Clone)]
pub(crate) enum ActiveModal {
    None,
    SynthInput,
    AddRef(AddRefModal),
    FilePicker(FilePickerModal),
    EditField(EditFieldModal),
    Confirm(ConfirmModal),
    Help,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct HitAreas {
    pub tab_overview: Rect,
    pub tab_history: Rect,
    pub tab_server: Rect,
    pub tab_settings: Rect,
    pub voice_list: Rect,
    pub history_list: Rect,
    pub server_toggle: Rect,
    pub server_cfg_list: Rect,
    pub path_panel: Rect,
    pub path_list: Rect,
    pub cfg_panel: Rect,
    pub cfg_list: Rect,
    pub picker_list: Rect,
}

pub(crate) fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    r.width > 0
        && r.height > 0
        && col >= r.x
        && col < r.x.saturating_add(r.width)
        && row >= r.y
        && row < r.y.saturating_add(r.height)
}

pub(crate) struct AppState {
    pub tab: Tab,
    pub hit: HitAreas,

    pub config_loc: ConfigLocation,
    pub history_path: PathBuf,
    pub config_dirty_since: Option<Instant>,

    pub model_path: Option<PathBuf>,
    pub codec_path: Option<PathBuf>,
    pub ref_dir: PathBuf,
    pub out_dir: PathBuf,
    pub device_id: usize,
    pub max_seq_len: usize,

    pub engine_state: EngineState,
    pub device_name: String,
    pub model_summary: String,
    pub server_meta: Option<ServerMeta>,

    pub status_line: String,
    pub last_error: Option<String>,

    pub vram_free_bytes: usize,
    pub vram_total_bytes: usize,
    pub host_rss_bytes: usize,

    pub voices: Vec<VoicePreset>,
    pub voice_idx: usize, // 0 = "(none / base)", 1.. = voices[idx-1]
    pub voice_scroll: usize,
    pub ref_extract_phase: Option<String>,

    pub history: Vec<JobRecord>,
    pub history_idx: usize,
    pub history_scroll: usize,
    pub next_job_id: usize,

    pub active_job: Option<ActiveStage>,

    pub modal: ActiveModal,
    pub input: TextInput,
    pub last_input: String,
    pub lang_idx: usize,
    pub auto_play: bool,
    pub random_seed: bool,
    pub seed_counter: u64,

    pub playing: Option<(Child, String)>,

    pub sampling: SamplingParams,
    pub default_sampling: SamplingParams,
    pub sampling_dirty: bool,

    pub settings_focus: SettingsFocus,
    pub path_idx: usize,
    pub cfg_idx: usize,

    pub server_cfg: ServerPrefs,
    pub auto_start_server: bool,
    pub server_cfg_idx: usize,
    pub server: Option<EmbeddedServerHandle>,
    pub server_snapshot: Option<ServerStatusSnapshot>,
    pub server_logs: VecDeque<ServerRequestLog>,
    pub restart_server_after_reload: bool,
    pub pending_auto_start_server: bool,

    pub should_quit: bool,
}

impl AppState {
    pub fn new(
        args: &TuiArgs,
        app_cfg: &AppConfig,
        config_loc: ConfigLocation,
        _cfg_existed: bool,
    ) -> Self {
        let model_path = args.model.clone().or_else(|| app_cfg.paths.model.clone());
        let codec_path = args.codec.clone().or_else(|| app_cfg.paths.codec.clone());
        let ref_dir = args
            .ref_dir
            .clone()
            .unwrap_or_else(|| app_cfg.paths.ref_dir.clone());
        let out_dir = args
            .out_dir
            .clone()
            .unwrap_or_else(|| app_cfg.paths.out_dir.clone());
        let device_id = args.device.unwrap_or(app_cfg.device.index);
        let max_seq_len = args.max_seq_len.unwrap_or(app_cfg.device.max_seq_len).clamp(512, 16384);

        let voices = scan_ref_dir(&ref_dir).unwrap_or_default();
        let voice_idx = if !app_cfg.tui.voice.is_empty() {
            voices
                .iter()
                .position(|v| v.name == app_cfg.tui.voice)
                .map(|i| i + 1)
                .unwrap_or(if voices.is_empty() { 0 } else { 1 })
        } else if voices.is_empty() {
            0
        } else {
            1
        };

        let lang_idx = LANGS
            .iter()
            .position(|l| l.eq_ignore_ascii_case(&app_cfg.tui.lang))
            .unwrap_or(0);

        let history_path = history_path_for(&config_loc.path);
        let history: Vec<JobRecord> = load_history(&history_path)
            .into_iter()
            .map(|r| JobRecord {
                id: r.id,
                timestamp: r.timestamp,
                voice: r.voice,
                lang: r.lang,
                text: r.text,
                out_path: r.out_path,
                stats: r.stats.into(),
            })
            .collect();
        let next_job_id = history.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let history_idx = history.len().saturating_sub(1);

        let sampling = app_cfg.sampling.to_sampling_params();
        let default_sampling = fallback_sampling();

        let models_valid = model_path.as_ref().is_some_and(|p| p.is_file())
            && codec_path.as_ref().is_some_and(|p| p.is_file());

        let (tab, engine_state, status_line, device_name, model_summary, pending_auto_start) =
            if models_valid {
                (
                    Tab::Overview,
                    EngineState::Loading,
                    "Loading models on CUDA device...".to_string(),
                    "initializing...".to_string(),
                    "loading...".to_string(),
                    app_cfg.tui.auto_start_server,
                )
            } else {
                (
                    Tab::Settings,
                    EngineState::Unconfigured,
                    "Select Talker & Codec GGUF models ([F] Scan, [Enter] Browse, [L] Load)"
                        .to_string(),
                    "not loaded".to_string(),
                    "not loaded".to_string(),
                    false,
                )
            };

        let mut app = Self {
            tab,
            hit: HitAreas::default(),
            config_loc,
            history_path,
            config_dirty_since: None,
            model_path,
            codec_path,
            ref_dir,
            out_dir,
            device_id,
            max_seq_len,
            engine_state,
            device_name,
            model_summary,
            server_meta: None,
            status_line,
            last_error: None,
            vram_free_bytes: 0,
            vram_total_bytes: 0,
            host_rss_bytes: read_host_rss_bytes(),
            voices,
            voice_idx,
            voice_scroll: 0,
            ref_extract_phase: None,
            history,
            history_idx,
            history_scroll: 0,
            next_job_id,
            active_job: None,
            modal: ActiveModal::None,
            input: TextInput::default(),
            last_input: String::new(),
            lang_idx,
            auto_play: app_cfg.tui.auto_play,
            random_seed: app_cfg.sampling.random_seed,
            seed_counter: 0,
            playing: None,
            sampling,
            default_sampling,
            sampling_dirty: true, // preserve persisted sampling until user explicitly resets
            settings_focus: SettingsFocus::Paths,
            path_idx: 0,
            cfg_idx: 0,
            server_cfg: app_cfg.server.clone(),
            auto_start_server: app_cfg.tui.auto_start_server,
            server_cfg_idx: 0,
            server: None,
            server_snapshot: None,
            server_logs: VecDeque::with_capacity(MAX_SERVER_LOGS),
            restart_server_after_reload: false,
            pending_auto_start_server: pending_auto_start,
            should_quit: false,
        };

        if !models_valid {
            // Silently hint discovered GGUFs without clobbering user config file.
            let found = app.find_gguf_candidates();
            let n_talker = found
                .iter()
                .filter(|(_, k)| matches!(k, GgufKind::Talker { .. }))
                .count();
            let n_codec = found
                .iter()
                .filter(|(_, k)| matches!(k, GgufKind::Codec))
                .count();
            if n_talker > 0 || n_codec > 0 {
                app.status_line = format!(
                    "Found {n_talker} Talker & {n_codec} Codec GGUF(s). Press [F] to auto-fill, [L] to load."
                );
            }
        }
        app
    }

    pub fn engine_ready(&self) -> bool {
        matches!(self.engine_state, EngineState::Ready)
    }

    pub fn mark_config_dirty(&mut self) {
        self.config_dirty_since = Some(Instant::now());
    }

    pub fn to_app_config(&self) -> AppConfig {
        let mut sampling = SamplingConfig::default();
        sampling.apply_sampling_params(&self.sampling);
        sampling.random_seed = self.random_seed;
        AppConfig {
            version: crate::config::CONFIG_VERSION,
            paths: crate::config::PathsConfig {
                model: self.model_path.clone(),
                codec: self.codec_path.clone(),
                ref_dir: self.ref_dir.clone(),
                out_dir: self.out_dir.clone(),
            },
            device: crate::config::DeviceConfig {
                index: self.device_id,
                max_seq_len: self.max_seq_len,
            },
            sampling,
            tui: crate::config::TuiPrefs {
                voice: if self.voice_idx == 0 {
                    String::new()
                } else {
                    self.selected_voice_name()
                },
                lang: LANGS[self.lang_idx].to_string(),
                auto_play: self.auto_play,
                auto_start_server: self.auto_start_server,
            },
            server: self.server_cfg.clone(),
        }
    }

    pub fn flush_config_if_dirty(&mut self, force: bool) {
        let Some(since) = self.config_dirty_since else {
            return;
        };
        if !force && since.elapsed().as_millis() < 300 {
            return;
        }
        let cfg = self.to_app_config();
        match save_config(&self.config_loc.path, &cfg) {
            Ok(()) => {
                self.config_dirty_since = None;
            }
            Err(e) => {
                self.config_dirty_since = None;
                self.last_error = Some(format!("save config failed: {e}"));
            }
        }
    }

    pub fn save_portable_config(&mut self) {
        let target = portable_cwd_config_path();
        let cfg = self.to_app_config();
        match save_config(&target, &cfg) {
            Ok(()) => {
                self.config_loc = ConfigLocation {
                    path: target.clone(),
                    source: ConfigSource::PortableCwd,
                };
                self.history_path = history_path_for(&self.config_loc.path);
                self.config_dirty_since = None;
                let _ = self.save_history_now();
                self.status_line = format!("Saved portable config to {}", target.display());
            }
            Err(e) => {
                self.last_error = Some(format!("save portable failed: {e}"));
            }
        }
    }

    pub fn save_history_now(&self) -> anyhow::Result<()> {
        let records: Vec<HistoryRecord> = self
            .history
            .iter()
            .map(|j| HistoryRecord {
                id: j.id,
                timestamp: j.timestamp.clone(),
                voice: j.voice.clone(),
                lang: j.lang.clone(),
                text: j.text.clone(),
                out_path: j.out_path.clone(),
                stats: SavedPerfStats::from(&j.stats),
            })
            .collect();
        save_history(&self.history_path, &records)
    }

    pub fn find_gguf_candidates(&self) -> Vec<(PathBuf, GgufKind)> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(parent) = self.model_path.as_ref().and_then(|p| p.parent()) {
            if !parent.as_os_str().is_empty() {
                dirs.push(parent.to_path_buf());
            }
        }
        dirs.push(PathBuf::from("."));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                dirs.push(p.to_path_buf());
            }
        }
        dirs.push(PathBuf::from("models"));

        let mut seen = Vec::<PathBuf>::new();
        let mut found = Vec::new();
        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            for item in scan_gguf_dir(&dir) {
                let key = std::fs::canonicalize(&item.path).unwrap_or_else(|_| item.path.clone());
                if !seen.contains(&key) {
                    seen.push(key);
                    found.push((item.path, item.kind));
                }
            }
        }
        found
    }

    pub fn auto_scan_gguf(&mut self) {
        let found = self.find_gguf_candidates();
        let talkers: Vec<PathBuf> = found
            .iter()
            .filter_map(|(p, k)| matches!(k, GgufKind::Talker { .. }).then_some(p.clone()))
            .collect();
        let codecs: Vec<PathBuf> = found
            .iter()
            .filter_map(|(p, k)| matches!(k, GgufKind::Codec).then_some(p.clone()))
            .collect();

        let mut filled = Vec::new();
        if self.model_path.as_ref().is_none_or(|p| !p.is_file()) {
            if let Some(t) = talkers.first() {
                self.model_path = Some(t.clone());
                filled.push(format!("talker={}", t.display()));
                self.mark_config_dirty();
            }
        }
        if self.codec_path.as_ref().is_none_or(|p| !p.is_file()) {
            if let Some(c) = codecs.first() {
                self.codec_path = Some(c.clone());
                filled.push(format!("codec={}", c.display()));
                self.mark_config_dirty();
            }
        }

        if !filled.is_empty() {
            self.last_error = None;
            self.status_line = format!("Auto-filled {} ([L] to load)", filled.join(", "));
        } else if talkers.is_empty() && codecs.is_empty() {
            self.status_line = "No Qwen3-TTS GGUF files found in ./, exe dir, or ./models".to_string();
        } else {
            self.status_line = format!(
                "Found {} Talker & {} Codec GGUF(s). Current paths already set.",
                talkers.len(),
                codecs.len()
            );
        }
    }

    pub fn effective_seed(&mut self) -> u64 {
        if !self.random_seed {
            return self.sampling.seed;
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        self.seed_counter = self.seed_counter.wrapping_add(1);
        let mut z = nanos ^ self.seed_counter.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn is_playing(&self) -> bool {
        self.playing.is_some()
    }

    pub fn poll_playback(&mut self) {
        let done = match self.playing.as_mut() {
            Some((child, _)) => !matches!(child.try_wait(), Ok(None)),
            None => false,
        };
        if done {
            self.playing = None;
        }
    }

    pub fn stop_playback(&mut self) -> bool {
        let Some((mut child, label)) = self.playing.take() else {
            return false;
        };
        if matches!(child.try_wait(), Ok(None)) {
            let _ = child.kill();
            let _ = child.wait();
            self.status_line = format!("Stopped playback: {label}");
            return true;
        }
        false
    }

    pub fn start_playback(&mut self, path: &PathBuf) {
        let _ = self.stop_playback();
        match play_wav_best_effort(path) {
            Ok((child, msg)) => {
                let label = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("audio.wav")
                    .to_string();
                self.playing = child.map(|c| (c, label));
                self.status_line = msg;
            }
            Err(e) => {
                self.last_error = Some(format!("{e}"));
            }
        }
    }

    pub fn sampling_summary(&self) -> String {
        let base = if !self.sampling.do_sample {
            "GREEDY".to_string()
        } else {
            format!(
                "T={:.2} K={} P={:.2}",
                self.sampling.temperature, self.sampling.top_k, self.sampling.top_p
            )
        };
        if self.random_seed {
            format!("{base} RAND")
        } else {
            base
        }
    }

    pub fn move_paths(&mut self, delta: isize) {
        let next = (self.path_idx as isize + delta).rem_euclid(PATH_ROW_COUNT as isize);
        self.path_idx = next as usize;
    }

    pub fn move_cfg(&mut self, delta: isize) {
        let next = (self.cfg_idx as isize + delta).rem_euclid(CFG_ROW_COUNT as isize);
        self.cfg_idx = next as usize;
    }

    pub fn move_server_cfg(&mut self, delta: isize) {
        let next =
            (self.server_cfg_idx as isize + delta).rem_euclid(SERVER_CFG_ROW_COUNT as isize);
        self.server_cfg_idx = next as usize;
    }

    pub fn adjust_path_setting(&mut self, idx: usize, dir: i32) {
        let sign = if dir >= 0 { 1 } else { -1 };
        match idx {
            4 => {
                self.device_id = (self.device_id as i32 + sign).clamp(0, 15) as usize;
                self.mark_config_dirty();
                self.status_line = format!("CUDA Device set to {} ([L] to reload)", self.device_id);
            }
            5 => {
                self.max_seq_len =
                    (self.max_seq_len as i32 + 512 * sign).clamp(512, 16384) as usize;
                self.mark_config_dirty();
                self.status_line = format!("Max Seq Len set to {} ([L] to reload)", self.max_seq_len);
            }
            _ => {}
        }
    }

    pub fn adjust_sampling(&mut self, idx: usize, dir: i32, step_mult: i32) {
        let sign = if dir >= 0 { 1 } else { -1 };
        match idx {
            0 => {
                self.sampling.do_sample = !self.sampling.do_sample;
                self.sampling.subtalker_do_sample = self.sampling.do_sample;
            }
            1 => {
                let next = round2(self.sampling.temperature + 0.05 * sign as f32).clamp(0.05, 2.00);
                self.sampling.temperature = next;
                self.sampling.subtalker_temperature = next;
            }
            2 => {
                let next = (self.sampling.top_k as i32 + 5 * sign).clamp(1, 200) as usize;
                self.sampling.top_k = next;
                self.sampling.subtalker_top_k = next;
            }
            3 => {
                let next = round2(self.sampling.top_p + 0.05 * sign as f32).clamp(0.10, 1.00);
                self.sampling.top_p = next;
                self.sampling.subtalker_top_p = next;
            }
            4 => {
                let next = round2(self.sampling.repetition_penalty + 0.05 * sign as f32)
                    .clamp(1.00, 2.00);
                self.sampling.repetition_penalty = next;
            }
            5 => {
                let next = (self.sampling.max_new_tokens as i32 + 64 * sign).clamp(64, 2048) as usize;
                self.sampling.max_new_tokens = next;
            }
            6 => {
                self.random_seed = !self.random_seed;
            }
            7 => {
                let delta = step_mult.max(1) as u64;
                self.sampling.seed = if sign > 0 {
                    self.sampling.seed.saturating_add(delta)
                } else {
                    self.sampling.seed.saturating_sub(delta)
                };
            }
            8 => {
                self.auto_play = !self.auto_play;
            }
            _ => return,
        }
        self.sampling_dirty = true;
        self.mark_config_dirty();
        self.status_line = format!(
            "Sampling: {} | RP={:.2} MaxF={} Seed={}({}) AutoPlay={}",
            self.sampling_summary(),
            self.sampling.repetition_penalty,
            self.sampling.max_new_tokens,
            self.sampling.seed,
            if self.random_seed { "Rand" } else { "Fix" },
            if self.auto_play { "On" } else { "Off" }
        );
    }

    pub fn adjust_server_cfg(&mut self, idx: usize, dir: i32) {
        let sign = if dir >= 0 { 1 } else { -1 };
        match idx {
            1 => {
                let next = (self.server_cfg.port as i32 + sign).clamp(1, 65535) as u16;
                self.server_cfg.port = next;
                self.mark_config_dirty();
                self.status_line = format!("Server port set to {next}");
            }
            4 => {
                let next = (self.server_cfg.stream_chunk_frames as i32 + sign).clamp(1, 64) as usize;
                self.server_cfg.stream_chunk_frames = next;
                self.mark_config_dirty();
                self.status_line = format!("Server stream chunk frames set to {next}");
            }
            5 => {
                self.auto_start_server = !self.auto_start_server;
                self.mark_config_dirty();
                self.status_line = format!(
                    "Auto-Start Server: {}",
                    if self.auto_start_server { "On" } else { "Off" }
                );
            }
            _ => {}
        }
    }

    pub fn reset_sampling(&mut self) {
        self.sampling = self.default_sampling.clone();
        self.random_seed = false;
        self.sampling_dirty = false;
        self.mark_config_dirty();
        self.status_line = "Reset sampling config to model defaults".to_string();
    }

    pub fn selected_voice_name(&self) -> String {
        if self.voice_idx == 0 {
            "(none)".to_string()
        } else {
            self.voices
                .get(self.voice_idx - 1)
                .map(|v| v.name.clone())
                .unwrap_or_else(|| "(none)".to_string())
        }
    }

    pub fn rescan_voices(&mut self) {
        let prev = self.selected_voice_name();
        match scan_ref_dir(&self.ref_dir) {
            Ok(list) => {
                self.voices = list;
                self.voice_idx = self
                    .voices
                    .iter()
                    .position(|v| v.name == prev)
                    .map(|i| i + 1)
                    .unwrap_or(0);
                self.status_line = format!(
                    "Reloaded {} voice(s) from {}",
                    self.voices.len(),
                    self.ref_dir.display()
                );
            }
            Err(e) => {
                self.last_error = Some(format!("rescan failed: {e}"));
                self.status_line = format!("Failed to scan {}", self.ref_dir.display());
            }
        }
    }

    pub fn move_voice(&mut self, delta: isize) {
        let total = self.voices.len() + 1;
        if total == 0 {
            return;
        }
        let next = (self.voice_idx as isize + delta).rem_euclid(total as isize);
        self.voice_idx = next as usize;
    }

    pub fn move_history(&mut self, delta: isize) {
        if self.history.is_empty() {
            return;
        }
        let next =
            (self.history_idx as isize + delta).clamp(0, (self.history.len() - 1) as isize);
        self.history_idx = next as usize;
    }

    pub fn push_server_log(&mut self, entry: ServerRequestLog) {
        if self.server_logs.len() >= MAX_SERVER_LOGS {
            self.server_logs.pop_front();
        }
        self.server_logs.push_back(entry);
    }

    pub fn server_running(&self) -> bool {
        self.server.is_some()
    }

    pub fn refresh_server_snapshot(&mut self) {
        self.server_snapshot = self.server.as_ref().map(|h| h.snapshot());
    }
}
