//! Interactive terminal UI (`qwentts-rs tui`) built with `ratatui` + `crossterm`.
//!
//! Layout follows `tui-overview.png` with the requested swaps:
//! - `02 SERVICE` -> `02 MEMORY` (VRAM gauge + Used/Total/Free + Host RSS)
//! - `04 MEMORY`  -> `04 VOICE / REF` (interactive preset selector scanning `--ref-dir`)

use crate::pipeline::{
    EngineConfig, PerfStats, SamplingParams, SynthesizeEvent, SynthesizeRequest, TtsEngine,
    VoiceCloneRef,
};
use crate::ref_store::{load_voice_clone_ref, scan_ref_dir, VoicePreset, DEFAULT_REF_DIR};
use crate::wav::write_wav_pcm16;
use anyhow::Result;
use clap::Args;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind, KeyModifiers,
    MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::io;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use time::{OffsetDateTime, UtcOffset};

const BG: Color = Color::Rgb(13, 17, 23);
const PANEL_BG: Color = Color::Rgb(17, 22, 30);
const BORDER: Color = Color::Rgb(48, 58, 75);
const BORDER_FOCUS: Color = Color::Rgb(78, 128, 190);
const HEADER: Color = Color::Rgb(110, 175, 255);
const MINT: Color = Color::Rgb(46, 224, 184);
const MAGENTA: Color = Color::Rgb(215, 130, 235);
const TEXT: Color = Color::Rgb(220, 228, 240);
const MUTED: Color = Color::Rgb(145, 158, 178);
const WARN: Color = Color::Rgb(245, 190, 85);
const ERR: Color = Color::Rgb(240, 95, 105);

const LANGS: [&str; 3] = ["auto", "Chinese", "English"];

#[derive(Debug, Clone, Args)]
pub struct TuiConfig {
    /// Path to talker GGUF model
    #[arg(short, long)]
    pub model: PathBuf,

    /// Path to 12 Hz codec GGUF model
    #[arg(short, long)]
    pub codec: PathBuf,

    /// Directory containing voice presets (<name>.{spk,rvq,txt})
    #[arg(long, default_value = DEFAULT_REF_DIR)]
    pub ref_dir: PathBuf,

    /// Output directory for generated WAV files
    #[arg(long, default_value = "./out")]
    pub out_dir: PathBuf,

    /// CUDA device index
    #[arg(long, default_value_t = 0)]
    pub device: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Overview,
    History,
    Device,
}

#[derive(Debug, Clone)]
struct JobRecord {
    id: usize,
    timestamp: String,
    voice: String,
    lang: String,
    text: String,
    out_path: PathBuf,
    stats: PerfStats,
}

#[derive(Debug, Clone)]
struct ActiveStage {
    phase: String,
    text: String,
    voice: String,
    lang: String,
    t_ctx: usize,
    frames: usize,
    elapsed_ms: f64,
}

enum UiCmd {
    Synthesize {
        job_id: usize,
        text: String,
        lang: String,
        voice_name: String,
        voice_clone: Option<VoiceCloneRef>,
        sampling: SamplingParams,
        out_path: PathBuf,
    },
    PollMem,
    Shutdown,
}

enum UiEvent {
    EngineReady {
        device_name: String,
        model_summary: String,
        free_bytes: usize,
        total_bytes: usize,
        default_sampling: SamplingParams,
    },
    EngineError(String),
    MemUpdate {
        free_bytes: usize,
        total_bytes: usize,
    },
    JobEvent(SynthesizeEvent),
    JobDone(JobRecord),
    JobFailed(String),
}

const CFG_ROW_COUNT: usize = 7;

fn fallback_sampling() -> SamplingParams {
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

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[derive(Debug, Default, Clone, Copy)]
struct HitAreas {
    tab_overview: Rect,
    tab_history: Rect,
    tab_device: Rect,
    voice_list: Rect,
    history_list: Rect,
    cfg_list: Rect,
}

fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    r.width > 0
        && r.height > 0
        && col >= r.x
        && col < r.x.saturating_add(r.width)
        && row >= r.y
        && row < r.y.saturating_add(r.height)
}

struct AppState {
    tab: Tab,
    hit: HitAreas,
    ref_dir: PathBuf,
    out_dir: PathBuf,
    model_path: PathBuf,
    codec_path: PathBuf,
    device_name: String,
    model_summary: String,
    engine_ready: bool,
    status_line: String,
    last_error: Option<String>,

    vram_free_bytes: usize,
    vram_total_bytes: usize,
    host_rss_bytes: usize,

    voices: Vec<VoicePreset>,
    voice_idx: usize, // 0 = "(none / base)", 1.. = voices[idx-1]
    voice_scroll: usize,

    history: Vec<JobRecord>,
    history_idx: usize,
    history_scroll: usize,
    next_job_id: usize,

    active_job: Option<ActiveStage>,

    show_input: bool,
    input_buf: String,
    input_cursor: usize,
    last_input: String,
    lang_idx: usize,
    show_help: bool,

    playing: Option<(Child, String)>,

    sampling: SamplingParams,
    default_sampling: SamplingParams,
    sampling_dirty: bool,
    cfg_idx: usize,

    should_quit: bool,
}

impl AppState {
    fn new(cfg: &TuiConfig) -> Self {
        let voices = scan_ref_dir(&cfg.ref_dir).unwrap_or_default();
        let voice_idx = if voices.is_empty() { 0 } else { 1 };
        let default_sampling = fallback_sampling();
        Self {
            tab: Tab::Overview,
            hit: HitAreas::default(),
            ref_dir: cfg.ref_dir.clone(),
            out_dir: cfg.out_dir.clone(),
            model_path: cfg.model.clone(),
            codec_path: cfg.codec.clone(),
            device_name: "initializing...".to_string(),
            model_summary: "loading...".to_string(),
            engine_ready: false,
            status_line: "Loading models on CUDA device...".to_string(),
            last_error: None,
            vram_free_bytes: 0,
            vram_total_bytes: 0,
            host_rss_bytes: read_host_rss_bytes(),
            voices,
            voice_idx,
            voice_scroll: 0,
            history: Vec::new(),
            history_idx: 0,
            history_scroll: 0,
            next_job_id: 1,
            active_job: None,
            show_input: false,
            input_buf: String::new(),
            input_cursor: 0,
            last_input: String::new(),
            lang_idx: 0,
            show_help: false,
            playing: None,
            sampling: default_sampling.clone(),
            default_sampling,
            sampling_dirty: false,
            cfg_idx: 0,
            should_quit: false,
        }
    }

    fn input_char_len(&self) -> usize {
        self.input_buf.chars().count()
    }

    fn input_byte_idx(&self, char_idx: usize) -> usize {
        if char_idx == 0 {
            return 0;
        }
        self.input_buf
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.input_buf.len())
    }

    fn input_insert_char(&mut self, c: char) {
        let len = self.input_char_len();
        if self.input_cursor > len {
            self.input_cursor = len;
        }
        let b = self.input_byte_idx(self.input_cursor);
        self.input_buf.insert(b, c);
        self.input_cursor += 1;
    }

    fn input_backspace(&mut self) {
        if self.input_cursor == 0 {
            return;
        }
        let len = self.input_char_len();
        if self.input_cursor > len {
            self.input_cursor = len;
        }
        let start = self.input_byte_idx(self.input_cursor - 1);
        let end = self.input_byte_idx(self.input_cursor);
        self.input_buf.replace_range(start..end, "");
        self.input_cursor -= 1;
    }

    fn input_delete(&mut self) {
        let len = self.input_char_len();
        if self.input_cursor >= len {
            return;
        }
        let start = self.input_byte_idx(self.input_cursor);
        let end = self.input_byte_idx(self.input_cursor + 1);
        self.input_buf.replace_range(start..end, "");
    }

    fn input_delete_prev_word(&mut self) {
        if self.input_cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.input_buf.chars().collect();
        let mut target = self.input_cursor.min(chars.len());
        while target > 0 && chars[target - 1].is_whitespace() {
            target -= 1;
        }
        while target > 0 && !chars[target - 1].is_whitespace() {
            target -= 1;
        }
        let start = self.input_byte_idx(target);
        let end = self.input_byte_idx(self.input_cursor.min(chars.len()));
        self.input_buf.replace_range(start..end, "");
        self.input_cursor = target;
    }

    fn input_clear_to_start(&mut self) {
        if self.input_cursor == 0 {
            self.input_buf.clear();
            return;
        }
        let end = self.input_byte_idx(self.input_cursor);
        self.input_buf.replace_range(0..end, "");
        self.input_cursor = 0;
    }

    fn input_clear_to_end(&mut self) {
        let start = self.input_byte_idx(self.input_cursor);
        self.input_buf.truncate(start);
    }

    fn is_playing(&self) -> bool {
        self.playing.is_some()
    }

    fn poll_playback(&mut self) {
        let done = match self.playing.as_mut() {
            Some((child, _)) => !matches!(child.try_wait(), Ok(None)),
            None => false,
        };
        if done {
            self.playing = None;
        }
    }

    fn stop_playback(&mut self) -> bool {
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

    fn start_playback(&mut self, path: &PathBuf) {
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

    fn sampling_summary(&self) -> String {
        if !self.sampling.do_sample {
            "GREEDY".to_string()
        } else {
            format!(
                "T={:.2} K={} P={:.2}",
                self.sampling.temperature, self.sampling.top_k, self.sampling.top_p
            )
        }
    }

    fn move_cfg(&mut self, delta: isize) {
        let next = (self.cfg_idx as isize + delta).rem_euclid(CFG_ROW_COUNT as isize);
        self.cfg_idx = next as usize;
    }

    fn adjust_sampling(&mut self, idx: usize, dir: i32) {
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
                self.sampling.seed = if sign > 0 {
                    self.sampling.seed.saturating_add(1)
                } else {
                    self.sampling.seed.saturating_sub(1)
                };
            }
            _ => return,
        }
        self.sampling_dirty = true;
        self.status_line = format!(
            "Sampling: {} | RP={:.2} MaxF={} Seed={}",
            self.sampling_summary(),
            self.sampling.repetition_penalty,
            self.sampling.max_new_tokens,
            self.sampling.seed
        );
    }

    fn reset_sampling(&mut self) {
        self.sampling = self.default_sampling.clone();
        self.sampling_dirty = false;
        self.status_line = "Reset sampling config to model defaults".to_string();
    }

    fn selected_voice_name(&self) -> String {
        if self.voice_idx == 0 {
            "(none)".to_string()
        } else {
            self.voices
                .get(self.voice_idx - 1)
                .map(|v| v.name.clone())
                .unwrap_or_else(|| "(none)".to_string())
        }
    }

    fn rescan_voices(&mut self) {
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
                self.status_line = format!("Reloaded {} voice(s) from {}", self.voices.len(), self.ref_dir.display());
            }
            Err(e) => {
                self.last_error = Some(format!("rescan failed: {e}"));
                self.status_line = format!("Failed to scan {}", self.ref_dir.display());
            }
        }
    }

    fn move_voice(&mut self, delta: isize) {
        let total = self.voices.len() + 1;
        if total == 0 {
            return;
        }
        let next = (self.voice_idx as isize + delta).rem_euclid(total as isize);
        self.voice_idx = next as usize;
    }

    fn move_history(&mut self, delta: isize) {
        if self.history.is_empty() {
            return;
        }
        let next = (self.history_idx as isize + delta).clamp(0, (self.history.len() - 1) as isize);
        self.history_idx = next as usize;
    }
}

fn read_host_rss_bytes() -> usize {
    let Ok(s) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let pages: usize = s
        .split_whitespace()
        .nth(1)
        .and_then(|tok| tok.parse().ok())
        .unwrap_or(0);
    pages.saturating_mul(4096)
}

fn format_mib(bytes: usize) -> String {
    format!("{:.0} MiB", (bytes as f64) / (1024.0 * 1024.0))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{out}...")
    } else {
        out
    }
}

static LOCAL_OFFSET: OnceLock<UtcOffset> = OnceLock::new();

fn local_offset() -> UtcOffset {
    *LOCAL_OFFSET.get_or_init(|| UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC))
}

fn local_hms() -> String {
    let dt = OffsetDateTime::now_utc().to_offset(local_offset());
    format!("{:02}:{:02}:{:02}", dt.hour(), dt.minute(), dt.second())
}

#[cfg(target_os = "windows")]
fn play_wav_best_effort(path: &PathBuf) -> Result<(Option<Child>, String)> {
    let escaped = path.display().to_string().replace('\'', "''");
    let script = format!("(New-Object Media.SoundPlayer '{escaped}').PlaySync()");
    match Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => Ok((Some(child), format!("Playing via PowerShell: {}", path.display()))),
        Err(_) => Ok((None, format!("Failed to launch PowerShell player. File: {}", path.display()))),
    }
}

#[cfg(not(target_os = "windows"))]
fn play_wav_best_effort(path: &PathBuf) -> Result<(Option<Child>, String)> {
    for (bin, args) in [("aplay", vec!["-q"]), ("ffplay", vec!["-nodisp", "-autoexit", "-loglevel", "quiet"])] {
        if let Ok(child) = Command::new(bin)
            .args(&args)
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            return Ok((Some(child), format!("Playing via {bin}: {}", path.display())));
        }
    }
    Ok((None, format!("No audio player found (aplay/ffplay). File: {}", path.display())))
}

fn spawn_engine_worker(
    cfg: TuiConfig,
    cmd_rx: mpsc::Receiver<UiCmd>,
    evt_tx: mpsc::Sender<UiEvent>,
) {
    thread::spawn(move || {
        let mut ecfg = EngineConfig::new(&cfg.model, &cfg.codec);
        ecfg.device_id = cfg.device;
        ecfg.quiet = true;

        let mut engine = match TtsEngine::load(ecfg) {
            Ok(e) => e,
            Err(err) => {
                let _ = evt_tx.send(UiEvent::EngineError(format!("{err:#}")));
                return;
            }
        };

        let device_name = engine
            .device_name()
            .unwrap_or_else(|_| format!("CUDA:{}", cfg.device));
        let (free_bytes, total_bytes) = engine.mem_info().unwrap_or((0, 0));
        let _ = evt_tx.send(UiEvent::EngineReady {
            device_name,
            model_summary: engine.model_info_summary(),
            free_bytes,
            total_bytes,
            default_sampling: engine.default_sampling(),
        });

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                UiCmd::Shutdown => break,
                UiCmd::PollMem => {
                    if let Ok((free_bytes, total_bytes)) = engine.mem_info() {
                        let _ = evt_tx.send(UiEvent::MemUpdate {
                            free_bytes,
                            total_bytes,
                        });
                    }
                }
                UiCmd::Synthesize {
                    job_id,
                    text,
                    lang,
                    voice_name,
                    voice_clone,
                    sampling,
                    out_path,
                } => {
                    let req = SynthesizeRequest {
                        text: text.clone(),
                        lang: lang.clone(),
                        speaker: None,
                        instruct: None,
                        voice_clone,
                        sampling,
                        dump_dir: None,
                    };
                    let tx_cb = evt_tx.clone();
                    let mut cb = move |ev: SynthesizeEvent| {
                        let _ = tx_cb.send(UiEvent::JobEvent(ev));
                    };
                    match engine.synthesize(&req, Some(&mut cb)) {
                        Ok(res) => {
                            if let Err(err) = write_wav_pcm16(&out_path, &res.samples, res.sample_rate) {
                                let _ = evt_tx.send(UiEvent::JobFailed(format!("write WAV failed: {err:#}")));
                            } else {
                                let _ = evt_tx.send(UiEvent::JobDone(JobRecord {
                                    id: job_id,
                                    timestamp: local_hms(),
                                    voice: voice_name,
                                    lang,
                                    text,
                                    out_path,
                                    stats: res.stats,
                                }));
                            }
                        }
                        Err(err) => {
                            let _ = evt_tx.send(UiEvent::JobFailed(format!("{err:#}")));
                        }
                    }
                    if let Ok((free_bytes, total_bytes)) = engine.mem_info() {
                        let _ = evt_tx.send(UiEvent::MemUpdate {
                            free_bytes,
                            total_bytes,
                        });
                    }
                }
            }
        }
    });
}

fn panel_block<'a>(title: &'a str, focused: bool) -> Block<'a> {
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default().fg(HEADER).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if focused { BORDER_FOCUS } else { BORDER }))
        .style(Style::default().bg(PANEL_BG).fg(TEXT))
}

fn render_top_bar(f: &mut Frame, area: Rect, app: &mut AppState) {
    let tab_span = |label: &str, active: bool| {
        if active {
            Span::styled(
                format!(" {label} "),
                Style::default()
                    .fg(BG)
                    .bg(MINT)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(format!(" {label} "), Style::default().fg(MUTED))
        }
    };
    let status_dot = if !app.engine_ready {
        Span::styled("● LOADING ", Style::default().fg(WARN).add_modifier(Modifier::BOLD))
    } else if app.active_job.is_some() {
        Span::styled("● RUNNING ", Style::default().fg(MINT).add_modifier(Modifier::BOLD))
    } else {
        Span::styled("● READY ", Style::default().fg(MINT))
    };

    // Record exact hitboxes matching the rendered spans:
    // " QWENTTS-RS " (12) + "│ " (2) => x0 = area.x + 14
    let x0 = area.x.saturating_add(14);
    app.hit.tab_overview = Rect::new(x0, area.y, 12, 1); // " 1 Overview "
    app.hit.tab_history = Rect::new(x0.saturating_add(13), area.y, 11, 1); // " 2 History "
    app.hit.tab_device = Rect::new(x0.saturating_add(25), area.y, 10, 1); // " 3 Device "

    let mut top_spans = vec![
        Span::styled(
            " QWENTTS-RS ",
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(BORDER)),
        tab_span("1 Overview", app.tab == Tab::Overview),
        Span::raw(" "),
        tab_span("2 History", app.tab == Tab::History),
        Span::raw(" "),
        tab_span("3 Device", app.tab == Tab::Device),
        Span::styled("  │  ", Style::default().fg(BORDER)),
        status_dot,
    ];
    if app.is_playing() {
        top_spans.push(Span::styled(
            "♪ PLAYING ",
            Style::default().fg(MAGENTA).add_modifier(Modifier::BOLD),
        ));
    }
    top_spans.push(Span::styled(
        truncate_chars(&app.device_name, 28),
        Style::default().fg(MUTED),
    ));
    let line = Line::from(top_spans);
    let p = Paragraph::new(line).style(Style::default().bg(BG).fg(TEXT));
    f.render_widget(p, area);
}

fn render_bottom_bar(f: &mut Frame, area: Rect, app: &AppState) {
    let mut keys = String::from(" [I] Synth  ");
    if app.is_playing() {
        keys.push_str("[Space/S] Stop  ");
    }
    keys.push_str("[↑↓/jk] Select  [R] Reload Refs  [1/2/3] Tabs  [?] Help  [Q] Quit");
    let status = if let Some(ref e) = app.last_error {
        Span::styled(format!("  ERR: {}", truncate_chars(e, 42)), Style::default().fg(ERR))
    } else {
        Span::styled(format!("  {}", truncate_chars(&app.status_line, 48)), Style::default().fg(MUTED))
    };
    let line = Line::from(vec![
        Span::styled(keys, Style::default().fg(HEADER)),
        status,
    ]);
    f.render_widget(Paragraph::new(line).style(Style::default().bg(BG)), area);
}

fn render_panel_01_inference(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("INFERENCE", app.active_job.is_some());
    let inner = block.inner(area);
    f.render_widget(block, area);

    let mut lines = Vec::new();
    if let Some(ref job) = app.active_job {
        lines.push(Line::from(vec![
            Span::styled("STATE   ", Style::default().fg(MUTED)),
            Span::styled(&job.phase, Style::default().fg(MINT).add_modifier(Modifier::BOLD)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("VOICE   ", Style::default().fg(MUTED)),
            Span::styled(&job.voice, Style::default().fg(TEXT)),
            Span::styled(format!("  [{}]", job.lang), Style::default().fg(MUTED)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("CTX     ", Style::default().fg(MUTED)),
            Span::styled(format!("{} tok", job.t_ctx), Style::default().fg(TEXT)),
            Span::styled("   FRAMES ", Style::default().fg(MUTED)),
            Span::styled(format!("{}", job.frames), Style::default().fg(MINT)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("ELAPSED ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.0} ms", job.elapsed_ms), Style::default().fg(TEXT)),
        ]));
        lines.push(Line::from(Span::styled(
            truncate_chars(&job.text, inner.width.saturating_sub(2) as usize),
            Style::default().fg(MUTED),
        )));
    } else if let Some(last) = app.history.last() {
        let speed = if last.stats.rtf > 0.0 { 1.0 / last.stats.rtf } else { 0.0 };
        lines.push(Line::from(vec![
            Span::styled("STATE   ", Style::default().fg(MUTED)),
            Span::styled("IDLE", Style::default().fg(MINT)),
            Span::styled("   ACTIVE VOICE ", Style::default().fg(MUTED)),
            Span::styled(app.selected_voice_name(), Style::default().fg(TEXT).add_modifier(Modifier::BOLD)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("LAST RTF ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.3}", last.stats.rtf),
                Style::default().fg(MINT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("  ({:.2}x realtime)", speed), Style::default().fg(TEXT)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("AUDIO   ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.2}s ({} f)", last.stats.audio_sec, last.stats.n_frames), Style::default().fg(TEXT)),
            Span::styled("   TOTAL ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.0} ms", last.stats.total_ms), Style::default().fg(TEXT)),
        ]));
        lines.push(Line::from(Span::styled(
            format!("Press [I] to enter text and synthesize with '{}'", app.selected_voice_name()),
            Style::default().fg(MUTED),
        )));
    } else {
        lines.push(Line::from(vec![
            Span::styled("STATE   ", Style::default().fg(MUTED)),
            Span::styled(
                if app.engine_ready { "READY" } else { "LOADING" },
                Style::default().fg(if app.engine_ready { MINT } else { WARN }).add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::styled("VOICE   ", Style::default().fg(MUTED)),
            Span::styled(app.selected_voice_name(), Style::default().fg(TEXT).add_modifier(Modifier::BOLD)),
        ]));
        lines.push(Line::from(Span::styled(
            format!("LANG    {}", LANGS[app.lang_idx]),
            Style::default().fg(MUTED),
        )));
        lines.push(Line::from(Span::styled(
            "No jobs yet. Press [I] to synthesize speech.",
            Style::default().fg(MUTED),
        )));
    }

    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_panel_02_memory(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("MEMORY", false);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let used = app.vram_total_bytes.saturating_sub(app.vram_free_bytes);
    let ratio = if app.vram_total_bytes > 0 {
        (used as f64 / app.vram_total_bytes as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .split(inner);

    let title = Line::from(vec![
        Span::styled("CUDA VRAM  ", Style::default().fg(MUTED)),
        Span::styled(format!("{:.1}%", ratio * 100.0), Style::default().fg(MAGENTA).add_modifier(Modifier::BOLD)),
    ]);
    f.render_widget(Paragraph::new(title), chunks[0]);

    let gauge = Gauge::default()
        .gauge_style(Style::default().fg(MAGENTA).bg(Color::Rgb(35, 42, 56)))
        .ratio(ratio)
        .label(format!("{} / {}", format_mib(used), format_mib(app.vram_total_bytes)));
    f.render_widget(gauge, chunks[1]);

    let detail = Line::from(vec![
        Span::styled("FREE ", Style::default().fg(MUTED)),
        Span::styled(format_mib(app.vram_free_bytes), Style::default().fg(MINT)),
        Span::styled("   HOST RSS ", Style::default().fg(MUTED)),
        Span::styled(
            if app.host_rss_bytes > 0 {
                format_mib(app.host_rss_bytes)
            } else {
                "N/A".to_string()
            },
            Style::default().fg(TEXT),
        ),
    ]);
    f.render_widget(Paragraph::new(detail), chunks[2]);
}

fn render_panel_03_speed_jobs(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("LAST JOBS", false);
    let inner = block.inner(area);
    f.render_widget(block, area);

    if app.history.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled("(no runs yet)", Style::default().fg(MUTED)))),
            inner,
        );
        return;
    }

    let text_w = inner.width.saturating_sub(38) as usize;
    let mut job_lines = vec![Line::from(Span::styled(
        "TIME      VOICE       DUR    RTF    TEXT",
        Style::default().fg(MUTED),
    ))];
    for job in app.history.iter().rev().take(inner.height.saturating_sub(1) as usize) {
        job_lines.push(Line::from(vec![
            Span::styled(format!("{}  ", job.timestamp), Style::default().fg(MUTED)),
            Span::styled(format!("{:<10}  ", truncate_chars(&job.voice, 10)), Style::default().fg(TEXT)),
            Span::styled(format!("{:>4.1}s  ", job.stats.audio_sec), Style::default().fg(TEXT)),
            Span::styled(format!("{:.3}  ", job.stats.rtf), Style::default().fg(MINT)),
            Span::styled(truncate_chars(&job.text, text_w.max(4)), Style::default().fg(MUTED)),
        ]));
    }
    f.render_widget(Paragraph::new(job_lines), inner);
}

fn render_panel_04_voice_ref(f: &mut Frame, area: Rect, app: &mut AppState) {
    let block = panel_block("VOICE", app.tab == Tab::Overview);
    let inner = block.inner(area);
    f.render_widget(block, area);
    app.hit.voice_list = inner;

    let visible_rows = (inner.height as usize).max(1);
    if app.voice_idx < app.voice_scroll {
        app.voice_scroll = app.voice_idx;
    } else if app.voice_idx >= app.voice_scroll + visible_rows {
        app.voice_scroll = app.voice_idx + 1 - visible_rows;
    }

    let mut items = Vec::with_capacity(app.voices.len() + 1);
    let base_sel = app.voice_idx == 0;
    items.push(ListItem::new(Line::from(vec![
        Span::styled(if base_sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
        Span::styled(
            "(none / base)",
            Style::default()
                .fg(if base_sel { MINT } else { TEXT })
                .add_modifier(if base_sel { Modifier::BOLD } else { Modifier::empty() }),
        ),
    ])));

    let preview_w = inner.width.saturating_sub(26) as usize;
    for (i, v) in app.voices.iter().enumerate() {
        let sel = app.voice_idx == i + 1;
        items.push(ListItem::new(Line::from(vec![
            Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
            Span::styled(
                format!("{:<12} ", truncate_chars(&v.name, 12)),
                Style::default()
                    .fg(if sel { MINT } else { TEXT })
                    .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
            ),
            Span::styled(format!("{:>3}f ", v.frames), Style::default().fg(MAGENTA)),
            Span::styled(
                truncate_chars(&v.text, preview_w.max(8)),
                Style::default().fg(MUTED),
            ),
        ])));
    }

    let list = List::new(items.into_iter().skip(app.voice_scroll).collect::<Vec<_>>());
    f.render_widget(list, inner);
}

fn render_panel_05_stages(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("LAST SUCCESS / STAGES", false);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let Some(last) = app.history.last() else {
        let msg = Paragraph::new(Line::from(Span::styled(
            format!("Ref dir: {}  |  Out dir: {}  |  Model: {}", app.ref_dir.display(), app.out_dir.display(), app.model_summary),
            Style::default().fg(MUTED),
        )));
        f.render_widget(msg, inner);
        return;
    };

    let s = &last.stats;
    let total = s.total_ms.max(1.0);
    let n_f = s.n_frames.max(1) as f64;
    let lines = vec![
        Line::from(vec![
            Span::styled(format!("#{} {}  ", last.id, last.timestamp), Style::default().fg(MUTED)),
            Span::styled(&last.voice, Style::default().fg(MINT).add_modifier(Modifier::BOLD)),
            Span::styled(format!("  -> {}", last.out_path.display()), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("build ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms", s.prompt_build_ms), Style::default().fg(TEXT)),
            Span::styled("   prefill ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms", s.prefill_ms), Style::default().fg(TEXT)),
            Span::styled("   talker ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms ({:.2}ms/f)", s.talker_decode_ms, s.talker_decode_ms / n_f), Style::default().fg(MINT)),
            Span::styled("   cp ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms ({:.2}ms/f)", s.code_predictor_ms, s.code_predictor_ms / n_f), Style::default().fg(MAGENTA)),
            Span::styled("   codec ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms", s.codec_decode_ms), Style::default().fg(HEADER)),
        ]),
        Line::from(Span::styled(
            format!(
                "total {:.1}ms  |  {:.2}s audio ({} frames)  |  RTF {:.3}  |  share: talker {:.0}% / cp {:.0}% / codec {:.0}%",
                total,
                s.audio_sec,
                s.n_frames,
                s.rtf,
                s.talker_decode_ms / total * 100.0,
                s.code_predictor_ms / total * 100.0,
                s.codec_decode_ms / total * 100.0,
            ),
            Style::default().fg(MUTED),
        )),
    ];
    f.render_widget(Paragraph::new(lines), inner);
}

fn render_overview(f: &mut Frame, area: Rect, app: &mut AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7),
            Constraint::Min(8),
            Constraint::Length(5),
        ])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(rows[0]);
    let mid = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(rows[1]);

    render_panel_01_inference(f, top[0], app);
    render_panel_02_memory(f, top[1], app);
    render_panel_03_speed_jobs(f, mid[0], app);
    render_panel_04_voice_ref(f, mid[1], app);
    render_panel_05_stages(f, rows[2], app);
}

fn render_history(f: &mut Frame, area: Rect, app: &mut AppState) {
    let block = panel_block("HISTORY (P: play, Space/S: stop, ↑↓/Click: select)", true);
    let inner = block.inner(area);
    f.render_widget(block, area);
    app.hit.history_list = inner;

    if app.history.is_empty() {
        f.render_widget(
            Paragraph::new("No completed synthesis jobs yet. Press [I] to synthesize."),
            inner,
        );
        return;
    }

    let visible_items = ((inner.height as usize) / 2).max(1);
    if app.history_idx < app.history_scroll {
        app.history_scroll = app.history_idx;
    } else if app.history_idx >= app.history_scroll + visible_items {
        app.history_scroll = app.history_idx + 1 - visible_items;
    }

    let items: Vec<ListItem> = app
        .history
        .iter()
        .enumerate()
        .skip(app.history_scroll)
        .map(|(i, j)| {
            let sel = i == app.history_idx;
            ListItem::new(vec![
                Line::from(vec![
                    Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                    Span::styled(format!("#{} {}  ", j.id, j.timestamp), Style::default().fg(MUTED)),
                    Span::styled(&j.voice, Style::default().fg(MINT).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        format!("  [{}]  {:.2}s  RTF {:.3}  {}", j.lang, j.stats.audio_sec, j.stats.rtf, j.out_path.display()),
                        Style::default().fg(TEXT),
                    ),
                ]),
                Line::from(Span::styled(
                    format!("    {}", truncate_chars(&j.text, inner.width.saturating_sub(6) as usize)),
                    Style::default().fg(MUTED),
                )),
            ])
        })
        .collect();

    f.render_widget(List::new(items), inner);
}

fn render_device(f: &mut Frame, area: Rect, app: &mut AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(10), Constraint::Min(10)])
        .split(area);

    let info_block = panel_block("DEVICE & MODEL", false);
    let info_inner = info_block.inner(rows[0]);
    f.render_widget(info_block, rows[0]);

    let used = app.vram_total_bytes.saturating_sub(app.vram_free_bytes);
    let info_lines = vec![
        Line::from(vec![Span::styled("GPU Device : ", Style::default().fg(MUTED)), Span::styled(&app.device_name, Style::default().fg(MINT))]),
        Line::from(vec![Span::styled("VRAM       : ", Style::default().fg(MUTED)), Span::styled(format!("{} used / {} total ({} free)", format_mib(used), format_mib(app.vram_total_bytes), format_mib(app.vram_free_bytes)), Style::default().fg(MAGENTA))]),
        Line::from(vec![
            Span::styled("Host RSS   : ", Style::default().fg(MUTED)),
            Span::styled(
                if app.host_rss_bytes > 0 {
                    format_mib(app.host_rss_bytes)
                } else {
                    "N/A".to_string()
                },
                Style::default().fg(TEXT),
            ),
        ]),
        Line::from(vec![Span::styled("Models     : ", Style::default().fg(MUTED)), Span::styled(&app.model_summary, Style::default().fg(TEXT))]),
        Line::from(vec![Span::styled("Talker GGUF: ", Style::default().fg(MUTED)), Span::styled(app.model_path.display().to_string(), Style::default().fg(TEXT))]),
        Line::from(vec![Span::styled("Codec GGUF : ", Style::default().fg(MUTED)), Span::styled(app.codec_path.display().to_string(), Style::default().fg(TEXT))]),
        Line::from(vec![Span::styled("Ref Dir    : ", Style::default().fg(MUTED)), Span::styled(app.ref_dir.display().to_string(), Style::default().fg(TEXT))]),
        Line::from(vec![Span::styled("Out Dir    : ", Style::default().fg(MUTED)), Span::styled(app.out_dir.display().to_string(), Style::default().fg(TEXT))]),
    ];
    f.render_widget(Paragraph::new(info_lines).wrap(Wrap { trim: false }), info_inner);

    let cfg_block = panel_block(
        "SAMPLING CONFIG (↑↓/Click select, ←→/-+ adjust, X reset)",
        true,
    );
    let cfg_inner = cfg_block.inner(rows[1]);
    f.render_widget(cfg_block, rows[1]);
    app.hit.cfg_list = cfg_inner;

    let s = &app.sampling;
    let greedy_hint = if !s.do_sample {
        "  (unused in Greedy)"
    } else {
        ""
    };
    let rows_data: [(&str, String, &str, bool); CFG_ROW_COUNT] = [
        (
            "Mode",
            if s.do_sample {
                "Sample".to_string()
            } else {
                "Greedy".to_string()
            },
            "  (Enter/Click toggles)",
            false,
        ),
        (
            "Temperature",
            format!("{:.2}", s.temperature),
            greedy_hint,
            !s.do_sample,
        ),
        (
            "Top-K",
            format!("{}", s.top_k),
            greedy_hint,
            !s.do_sample,
        ),
        (
            "Top-P",
            format!("{:.2}", s.top_p),
            greedy_hint,
            !s.do_sample,
        ),
        (
            "Repetition Penalty",
            format!("{:.2}", s.repetition_penalty),
            "  (1.00 - 2.00)",
            false,
        ),
        (
            "Max Frames",
            format!("{} (~{:.0}s)", s.max_new_tokens, s.max_new_tokens as f64 / 12.5),
            "  (12.5 Hz)",
            false,
        ),
        (
            "Seed",
            format!("{}", s.seed),
            "  (RNG seed)",
            false,
        ),
    ];

    let mut cfg_lines = Vec::with_capacity(CFG_ROW_COUNT + 3);
    for (i, (label, val, hint, dimmed)) in rows_data.iter().enumerate() {
        let sel = i == app.cfg_idx;
        let val_color = if *dimmed {
            MUTED
        } else if sel {
            MINT
        } else {
            TEXT
        };
        let btn_color = if sel { HEADER } else { MUTED };
        // Fixed column layout so mouse hitboxes match:
        // [0..2] "▸ " / "  " | [2..22] label | [22] " " | [23..26] "[-]" | [26..42] value | [42..45] "[+]"
        cfg_lines.push(Line::from(vec![
            Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
            Span::styled(
                format!("{label:<20} "),
                Style::default()
                    .fg(if sel { TEXT } else { MUTED })
                    .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
            ),
            Span::styled("[-]", Style::default().fg(btn_color)),
            Span::styled(
                format!(" {val:^14} "),
                Style::default()
                    .fg(val_color)
                    .add_modifier(if sel && !*dimmed { Modifier::BOLD } else { Modifier::empty() }),
            ),
            Span::styled("[+]", Style::default().fg(btn_color)),
            Span::styled(*hint, Style::default().fg(MUTED)),
        ]));
    }
    if cfg_inner.height >= (CFG_ROW_COUNT as u16) + 3 {
        cfg_lines.push(Line::from(Span::raw("")));
        cfg_lines.push(Line::from(Span::styled(
            "Add new reference voice via CLI (WAV only):",
            Style::default().fg(HEADER),
        )));
        cfg_lines.push(Line::from(Span::styled(
            "  qwentts-rs add-ref -m <talker.gguf> -c <codec.gguf> -n <name> -a <ref.wav> -t \"transcript\"",
            Style::default().fg(MUTED),
        )));
    }
    f.render_widget(Paragraph::new(cfg_lines), cfg_inner);
}

fn centered_rect(percent_x: u16, height: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(height),
            Constraint::Min(1),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

fn render_input_modal(f: &mut Frame, app: &AppState) {
    let popup = centered_rect(80, 10, f.area());
    f.render_widget(Clear, popup);
    let title = format!(
        " SYNTHESIZE  |  Voice: {}  |  Lang: {} (Tab)  |  {} ",
        app.selected_voice_name(),
        LANGS[app.lang_idx],
        app.sampling_summary()
    );
    let block = Block::default()
        .title(Span::styled(title, Style::default().fg(MINT).add_modifier(Modifier::BOLD)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MINT))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);

    let len = app.input_char_len();
    let cur = app.input_cursor.min(len);
    let b_cur = app.input_byte_idx(cur);
    let before = &app.input_buf[..b_cur];
    let mut input_spans = vec![Span::styled(
        before,
        Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
    )];
    if cur < len {
        let b_next = app.input_byte_idx(cur + 1);
        input_spans.push(Span::styled(
            &app.input_buf[b_cur..b_next],
            Style::default()
                .fg(BG)
                .bg(MINT)
                .add_modifier(Modifier::BOLD),
        ));
        input_spans.push(Span::styled(
            &app.input_buf[b_next..],
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ));
    } else {
        input_spans.push(Span::styled("█", Style::default().fg(MINT)));
    }

    let lines = vec![
        Line::from(Span::styled(
            "←→/Home/End move  Bksp/Del edit  Ctrl+U clear  ↑ recall  Tab lang  Enter run  Esc hide",
            Style::default().fg(MUTED),
        )),
        Line::from(Span::raw("")),
        Line::from(input_spans),
    ];
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_help_modal(f: &mut Frame, app: &AppState) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    match app.tab {
        Tab::Overview => {
            lines.push(Line::from("  ↑↓ / j/k / Click   Select voice preset"));
            lines.push(Line::from("  Enter              Confirm active voice"));
            if app.is_playing() {
                lines.push(Line::from("  Space / S          Stop audio playback"));
            }
        }
        Tab::History => {
            lines.push(Line::from("  ↑↓ / j/k / Click   Select history item"));
            lines.push(Line::from("  P                  Play selected WAV (stops previous)"));
            lines.push(Line::from("  Space / S          Stop audio playback"));
        }
        Tab::Device => {
            lines.push(Line::from("  ↑↓ / j/k / Click   Select sampling parameter"));
            lines.push(Line::from("  ←→ / h/l / -+      Adjust parameter (or click [-]/[+])"));
            lines.push(Line::from("  Enter / Space      Toggle Sample / Greedy mode"));
            lines.push(Line::from("  X                  Reset sampling config to defaults"));
        }
    }
    lines.push(Line::from("  I                  Open input modal (←→/Del/Home/End/Ctrl+U/↑)"));
    lines.push(Line::from("  R                  Rescan --ref-dir for voice presets"));
    lines.push(Line::from("  1 / 2 / 3 / Click  Switch tabs: Overview / History / Device"));
    lines.push(Line::from("  ? / Esc            Toggle or close help overlay"));
    lines.push(Line::from("  Q                  Quit"));

    let height = ((lines.len() as u16) + 2).min(f.area().height);
    let popup = centered_rect(70, height, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(" KEYBINDINGS ", Style::default().fg(HEADER).add_modifier(Modifier::BOLD)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER_FOCUS))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);
    f.render_widget(Paragraph::new(lines), inner);
}

fn draw_ui(f: &mut Frame, app: &mut AppState) {
    app.hit = HitAreas::default();
    let bg_fill = Block::default().style(Style::default().bg(BG));
    f.render_widget(bg_fill, f.area());

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(10),
            Constraint::Length(1),
        ])
        .split(f.area());

    render_top_bar(f, root[0], app);
    match app.tab {
        Tab::Overview => render_overview(f, root[1], app),
        Tab::History => render_history(f, root[1], app),
        Tab::Device => render_device(f, root[1], app),
    }
    render_bottom_bar(f, root[2], app);

    if app.show_input {
        render_input_modal(f, app);
    } else if app.show_help {
        render_help_modal(f, app);
    }
}

fn handle_key(app: &mut AppState, code: KeyCode, mods: KeyModifiers, cmd_tx: &mpsc::Sender<UiCmd>) {
    if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
        app.should_quit = true;
        return;
    }

    if app.show_input {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        match code {
            KeyCode::Esc => {
                app.show_input = false;
            }
            KeyCode::Tab => {
                app.lang_idx = (app.lang_idx + 1) % LANGS.len();
            }
            KeyCode::Left => {
                app.input_cursor = app.input_cursor.saturating_sub(1);
            }
            KeyCode::Right => {
                app.input_cursor = (app.input_cursor + 1).min(app.input_char_len());
            }
            KeyCode::Home => {
                app.input_cursor = 0;
            }
            KeyCode::End => {
                app.input_cursor = app.input_char_len();
            }
            KeyCode::Up => {
                if app.input_buf.is_empty() && !app.last_input.is_empty() {
                    app.input_buf = app.last_input.clone();
                    app.input_cursor = app.input_char_len();
                }
            }
            KeyCode::Backspace => {
                app.input_backspace();
            }
            KeyCode::Delete => {
                app.input_delete();
            }
            KeyCode::Char('a') if ctrl => {
                app.input_cursor = 0;
            }
            KeyCode::Char('e') if ctrl => {
                app.input_cursor = app.input_char_len();
            }
            KeyCode::Char('u') if ctrl => {
                app.input_clear_to_start();
            }
            KeyCode::Char('k') if ctrl => {
                app.input_clear_to_end();
            }
            KeyCode::Char('w') if ctrl => {
                app.input_delete_prev_word();
            }
            KeyCode::Enter => {
                let text = app.input_buf.trim().to_string();
                if text.is_empty() {
                    app.show_input = false;
                    return;
                }
                if !app.engine_ready {
                    app.last_error = Some("engine still loading".to_string());
                    return;
                }
                if app.active_job.is_some() {
                    app.last_error = Some("synthesis already running".to_string());
                    return;
                }
                let voice_name = app.selected_voice_name();
                let voice_clone = if app.voice_idx == 0 {
                    None
                } else {
                    match load_voice_clone_ref(&app.ref_dir, &voice_name) {
                        Ok((spk, codes, frames, ref_txt)) => Some(VoiceCloneRef {
                            ref_spk_emb: spk,
                            ref_codes: Some((codes, frames)),
                            ref_text: Some(ref_txt),
                        }),
                        Err(e) => {
                            app.last_error = Some(format!("load voice '{voice_name}' failed: {e}"));
                            return;
                        }
                    }
                };
                let job_id = app.next_job_id;
                app.next_job_id += 1;
                let lang = LANGS[app.lang_idx].to_string();
                let out_path = app.out_dir.join(format!("tts_{job_id:04}_{}.wav", local_hms().replace(':', "")));
                app.last_error = None;
                app.status_line = format!("Queued job #{job_id} ({voice_name})");
                app.active_job = Some(ActiveStage {
                    phase: "BUILDING PROMPT".to_string(),
                    text: text.clone(),
                    voice: voice_name.clone(),
                    lang: lang.clone(),
                    t_ctx: 0,
                    frames: 0,
                    elapsed_ms: 0.0,
                });
                let _ = cmd_tx.send(UiCmd::Synthesize {
                    job_id,
                    text: text.clone(),
                    lang,
                    voice_name,
                    voice_clone,
                    sampling: app.sampling.clone(),
                    out_path,
                });
                app.last_input = text;
                app.input_buf.clear();
                app.input_cursor = 0;
                app.show_input = false;
            }
            KeyCode::Char(c) if !ctrl => {
                app.input_insert_char(c);
            }
            _ => {}
        }
        return;
    }

    if app.show_help {
        if matches!(code, KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Char('Q')) {
            app.show_help = false;
        }
        return;
    }

    match code {
        KeyCode::Char('q') | KeyCode::Char('Q') => app.should_quit = true,
        KeyCode::Char('1') => app.tab = Tab::Overview,
        KeyCode::Char('2') => app.tab = Tab::History,
        KeyCode::Char('3') => app.tab = Tab::Device,
        KeyCode::Char('?') => app.show_help = true,
        KeyCode::Char('i') | KeyCode::Char('I') => {
            app.show_input = true;
            app.last_error = None;
        }
        KeyCode::Char('r') | KeyCode::Char('R') => app.rescan_voices(),
        KeyCode::Up | KeyCode::Char('k') => match app.tab {
            Tab::Overview => app.move_voice(-1),
            Tab::History => app.move_history(-1),
            Tab::Device => app.move_cfg(-1),
        },
        KeyCode::Down | KeyCode::Char('j') => match app.tab {
            Tab::Overview => app.move_voice(1),
            Tab::History => app.move_history(1),
            Tab::Device => app.move_cfg(1),
        },
        KeyCode::Left | KeyCode::Char('h') | KeyCode::Char('-') if app.tab == Tab::Device => {
            app.adjust_sampling(app.cfg_idx, -1);
        }
        KeyCode::Right | KeyCode::Char('l') | KeyCode::Char('+') | KeyCode::Char('=')
            if app.tab == Tab::Device =>
        {
            app.adjust_sampling(app.cfg_idx, 1);
        }
        KeyCode::Char('x') | KeyCode::Char('X') if app.tab == Tab::Device => {
            app.reset_sampling();
        }
        KeyCode::Enter if app.tab == Tab::Device && app.cfg_idx == 0 => {
            app.adjust_sampling(0, 1);
        }
        KeyCode::Char(' ') => {
            if app.tab == Tab::Device && app.cfg_idx == 0 {
                app.adjust_sampling(0, 1);
            } else if app.is_playing() {
                app.stop_playback();
            }
        }
        KeyCode::Char('s') | KeyCode::Char('S') => {
            let _ = app.stop_playback();
        }
        KeyCode::Enter if app.tab == Tab::Overview => {
            app.status_line = format!("Active voice set to '{}'", app.selected_voice_name());
        }
        KeyCode::Char('p') | KeyCode::Char('P') if app.tab == Tab::History => {
            if let Some(path) = app.history.get(app.history_idx).map(|j| j.out_path.clone()) {
                app.start_playback(&path);
            }
        }
        _ => {}
    }
}

fn drain_events(app: &mut AppState, evt_rx: &mpsc::Receiver<UiEvent>) {
    while let Ok(ev) = evt_rx.try_recv() {
        match ev {
            UiEvent::EngineReady {
                device_name,
                model_summary,
                free_bytes,
                total_bytes,
                default_sampling,
            } => {
                app.device_name = device_name;
                app.model_summary = model_summary;
                app.vram_free_bytes = free_bytes;
                app.vram_total_bytes = total_bytes;
                app.default_sampling = default_sampling.clone();
                if !app.sampling_dirty {
                    app.sampling = default_sampling;
                }
                app.engine_ready = true;
                app.status_line = "Engine ready. Press [I] to synthesize.".to_string();
            }
            UiEvent::EngineError(err) => {
                app.last_error = Some(err);
                app.status_line = "Engine failed to initialize".to_string();
            }
            UiEvent::MemUpdate {
                free_bytes,
                total_bytes,
            } => {
                app.vram_free_bytes = free_bytes;
                app.vram_total_bytes = total_bytes;
                app.host_rss_bytes = read_host_rss_bytes();
            }
            UiEvent::JobEvent(sev) => {
                if let Some(ref mut job) = app.active_job {
                    match sev {
                        SynthesizeEvent::PromptBuilt { t_ctx, elapsed_ms } => {
                            job.phase = "PREFILL".to_string();
                            job.t_ctx = t_ctx;
                            job.elapsed_ms = elapsed_ms;
                        }
                        SynthesizeEvent::PrefillDone { t_ctx, elapsed_ms } => {
                            job.phase = "GENERATING".to_string();
                            job.t_ctx = t_ctx;
                            job.elapsed_ms = elapsed_ms;
                        }
                        SynthesizeEvent::FrameGenerated { step, elapsed_ms, .. } => {
                            job.phase = "GENERATING".to_string();
                            job.frames = step + 1;
                            job.elapsed_ms = elapsed_ms;
                        }
                        SynthesizeEvent::CodecStarted { n_frames } => {
                            job.phase = "CODEC DECODE".to_string();
                            job.frames = n_frames;
                        }
                        SynthesizeEvent::AudioReady { .. } => {
                            job.phase = "SAVING WAV".to_string();
                        }
                    }
                }
            }
            UiEvent::JobDone(rec) => {
                app.status_line = format!(
                    "Saved {} ({:.2}s, RTF {:.3})",
                    rec.out_path.display(),
                    rec.stats.audio_sec,
                    rec.stats.rtf
                );
                app.active_job = None;
                app.history.push(rec);
                app.history_idx = app.history.len() - 1;
            }
            UiEvent::JobFailed(err) => {
                app.active_job = None;
                app.last_error = Some(err);
                app.status_line = "Synthesis failed".to_string();
            }
        }
    }
}

fn handle_mouse(app: &mut AppState, me: MouseEvent) {
    if app.show_input {
        return;
    }
    if app.show_help {
        if matches!(me.kind, MouseEventKind::Down(MouseButton::Left)) {
            app.show_help = false;
        }
        return;
    }

    match me.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            if rect_contains(app.hit.tab_overview, me.column, me.row) {
                app.tab = Tab::Overview;
            } else if rect_contains(app.hit.tab_history, me.column, me.row) {
                app.tab = Tab::History;
            } else if rect_contains(app.hit.tab_device, me.column, me.row) {
                app.tab = Tab::Device;
            } else if app.tab == Tab::Overview
                && rect_contains(app.hit.voice_list, me.column, me.row)
            {
                let idx = app.voice_scroll + (me.row - app.hit.voice_list.y) as usize;
                if idx <= app.voices.len() {
                    app.voice_idx = idx;
                    app.status_line = format!("Active voice set to '{}'", app.selected_voice_name());
                }
            } else if app.tab == Tab::History
                && rect_contains(app.hit.history_list, me.column, me.row)
            {
                let idx = app.history_scroll + ((me.row - app.hit.history_list.y) as usize) / 2;
                if idx < app.history.len() {
                    app.history_idx = idx;
                }
            } else if app.tab == Tab::Device && rect_contains(app.hit.cfg_list, me.column, me.row) {
                let idx = (me.row - app.hit.cfg_list.y) as usize;
                if idx < CFG_ROW_COUNT {
                    app.cfg_idx = idx;
                    let rel_x = me.column - app.hit.cfg_list.x;
                    if (23..26).contains(&rel_x) {
                        app.adjust_sampling(idx, -1);
                    } else if (42..45).contains(&rel_x) {
                        app.adjust_sampling(idx, 1);
                    } else if idx == 0 && (26..42).contains(&rel_x) {
                        app.adjust_sampling(0, 1);
                    }
                }
            }
        }
        MouseEventKind::ScrollUp => {
            if app.tab == Tab::Overview && rect_contains(app.hit.voice_list, me.column, me.row) {
                app.move_voice(-1);
            } else if app.tab == Tab::History
                && rect_contains(app.hit.history_list, me.column, me.row)
            {
                app.move_history(-1);
            } else if app.tab == Tab::Device && rect_contains(app.hit.cfg_list, me.column, me.row) {
                app.move_cfg(-1);
            }
        }
        MouseEventKind::ScrollDown => {
            if app.tab == Tab::Overview && rect_contains(app.hit.voice_list, me.column, me.row) {
                app.move_voice(1);
            } else if app.tab == Tab::History
                && rect_contains(app.hit.history_list, me.column, me.row)
            {
                app.move_history(1);
            } else if app.tab == Tab::Device && rect_contains(app.hit.cfg_list, me.column, me.row) {
                app.move_cfg(1);
            }
        }
        _ => {}
    }
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen);
}

pub fn run_tui(cfg: TuiConfig) -> Result<()> {
    let _ = local_offset();
    let _ = std::fs::create_dir_all(&cfg.out_dir);

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal();
        prev_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let (cmd_tx, cmd_rx) = mpsc::channel::<UiCmd>();
    let (evt_tx, evt_rx) = mpsc::channel::<UiEvent>();
    spawn_engine_worker(cfg.clone(), cmd_rx, evt_tx);

    let mut app = AppState::new(&cfg);
    let mut last_mem_poll = Instant::now();

    let res = (|| -> Result<()> {
        loop {
            app.poll_playback();
            drain_events(&mut app, &evt_rx);
            if app.engine_ready
                && app.active_job.is_none()
                && last_mem_poll.elapsed() >= Duration::from_secs(2)
            {
                let _ = cmd_tx.send(UiCmd::PollMem);
                app.host_rss_bytes = read_host_rss_bytes();
                last_mem_poll = Instant::now();
            }

            terminal.draw(|f| draw_ui(f, &mut app))?;

            if event::poll(Duration::from_millis(80))? {
                match event::read()? {
                    Event::Key(k) if matches!(k.kind, KeyEventKind::Press | KeyEventKind::Repeat) => {
                        handle_key(&mut app, k.code, k.modifiers, &cmd_tx);
                    }
                    Event::Mouse(m) => {
                        handle_mouse(&mut app, m);
                    }
                    _ => {}
                }
            }
            if app.should_quit {
                break;
            }
        }
        Ok(())
    })();

    let _ = app.stop_playback();
    let _ = cmd_tx.send(UiCmd::Shutdown);
    restore_terminal();
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn sample_app() -> AppState {
        let cfg = TuiConfig {
            model: PathBuf::from("talker.gguf"),
            codec: PathBuf::from("codec.gguf"),
            ref_dir: PathBuf::from("./ref"),
            out_dir: PathBuf::from("./out"),
            device: 0,
        };
        let mut app = AppState::new(&cfg);
        app.engine_ready = true;
        app.device_name = "Orin".to_string();
        app.model_summary = "talker=0.6b base 28L".to_string();
        app.vram_total_bytes = 8 * 1024 * 1024 * 1024;
        app.vram_free_bytes = 5 * 1024 * 1024 * 1024;
        app.voices = vec![VoicePreset {
            name: "vertin1".to_string(),
            spk_path: PathBuf::from("./ref/vertin1.spk"),
            rvq_path: PathBuf::from("./ref/vertin1.rvq"),
            txt_path: PathBuf::from("./ref/vertin1.txt"),
            text: "Hello from reference audio".to_string(),
            frames: 94,
        }];
        app.voice_idx = 1;
        app.history.push(JobRecord {
            id: 1,
            timestamp: "12:34:56".to_string(),
            voice: "vertin1".to_string(),
            lang: "English".to_string(),
            text: "Testing synthesis output.".to_string(),
            out_path: PathBuf::from("./out/tts_0001.wav"),
            stats: PerfStats {
                prompt_build_ms: 12.0,
                prefill_ms: 330.0,
                talker_decode_ms: 700.0,
                code_predictor_ms: 1600.0,
                codec_decode_ms: 1000.0,
                total_ms: 3642.0,
                n_frames: 72,
                audio_sec: 5.76,
                rtf: 0.632,
            },
        });
        app
    }

    fn buffer_text(term: &Terminal<TestBackend>) -> String {
        let buf = term.backend().buffer();
        let mut s = String::new();
        for y in 0..buf.area.height {
            let mut skip_next = false;
            for x in 0..buf.area.width {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let sym = buf[(x, y)].symbol();
                s.push_str(sym);
                if sym.chars().next().is_some_and(|c| c as u32 >= 0x2E80) {
                    skip_next = true;
                }
            }
            s.push('\n');
        }
        s
    }

    #[test]
    fn render_overview_has_swapped_panels() {
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app();
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let txt = buffer_text(&term);
        assert!(txt.contains("INFERENCE"));
        assert!(txt.contains("MEMORY"));
        assert!(txt.contains("LAST JOBS"));
        assert!(txt.contains("VOICE"));
        assert!(txt.contains("LAST SUCCESS / STAGES"));
        assert!(txt.contains("vertin1"));
    }

    #[test]
    fn render_history_device_and_modal() {
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app();

        app.tab = Tab::History;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("tts_0001.wav"));

        app.tab = Tab::Device;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let dev_txt = buffer_text(&term);
        assert!(dev_txt.contains("DEVICE & MODEL"));
        assert!(dev_txt.contains("SAMPLING CONFIG"));

        app.tab = Tab::Overview;
        app.show_input = true;
        app.input_buf = "你好世界".to_string();
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("你好世界"));
    }

    #[test]
    fn mouse_click_switches_tabs_and_selects_items() {
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app();
        let mut job2 = app.history[0].clone();
        job2.id = 2;
        job2.out_path = PathBuf::from("./out/tts_0002.wav");
        app.history.push(job2);

        let click = |col, row| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hit = app.hit;
        handle_mouse(&mut app, click(hit.tab_history.x + 1, hit.tab_history.y));
        assert_eq!(app.tab, Tab::History);

        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hit = app.hit;
        handle_mouse(&mut app, click(hit.history_list.x + 1, hit.history_list.y + 2));
        assert_eq!(app.history_idx, 1);
        handle_mouse(&mut app, click(hit.history_list.x + 1, hit.history_list.y));
        assert_eq!(app.history_idx, 0);

        handle_mouse(&mut app, click(hit.tab_device.x + 1, hit.tab_device.y));
        assert_eq!(app.tab, Tab::Device);

        handle_mouse(&mut app, click(hit.tab_overview.x + 1, hit.tab_overview.y));
        assert_eq!(app.tab, Tab::Overview);

        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hit = app.hit;
        handle_mouse(&mut app, click(hit.voice_list.x + 1, hit.voice_list.y));
        assert_eq!(app.voice_idx, 0);
        handle_mouse(&mut app, click(hit.voice_list.x + 1, hit.voice_list.y + 1));
        assert_eq!(app.voice_idx, 1);
    }

    #[test]
    fn device_sampling_config_keyboard_and_mouse() {
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app();
        app.tab = Tab::Device;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let cfg_area = app.hit.cfg_list;

        let click = |col, row| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        // Click [+] on Temperature row (row 1, col 42..45).
        handle_mouse(&mut app, click(cfg_area.x + 43, cfg_area.y + 1));
        assert!((app.sampling.temperature - 0.95).abs() < 1e-5);
        assert!((app.sampling.subtalker_temperature - 0.95).abs() < 1e-5);

        // Click [-] on Top-K row (row 2, col 23..26).
        handle_mouse(&mut app, click(cfg_area.x + 24, cfg_area.y + 2));
        assert_eq!(app.sampling.top_k, 45);
        assert_eq!(app.sampling.subtalker_top_k, 45);

        // Click Mode value (row 0, col 26..42) to toggle Sample -> Greedy.
        handle_mouse(&mut app, click(cfg_area.x + 30, cfg_area.y));
        assert!(!app.sampling.do_sample);
        assert!(!app.sampling.subtalker_do_sample);

        // Press X to reset back to defaults.
        let (tx, _rx) = mpsc::channel();
        handle_key(&mut app, KeyCode::Char('x'), KeyModifiers::NONE, &tx);
        assert!(app.sampling.do_sample);
        assert!((app.sampling.temperature - 0.90).abs() < 1e-5);
        assert_eq!(app.sampling.top_k, 50);
    }

    #[test]
    fn input_modal_cursor_editing_utf8() {
        let mut app = sample_app();
        app.show_input = true;
        let (tx, _rx) = mpsc::channel();
        for c in "你好世界".chars() {
            handle_key(&mut app, KeyCode::Char(c), KeyModifiers::NONE, &tx);
        }
        assert_eq!(app.input_buf, "你好世界");
        assert_eq!(app.input_cursor, 4);

        // Move left 2 chars and insert comma.
        handle_key(&mut app, KeyCode::Left, KeyModifiers::NONE, &tx);
        handle_key(&mut app, KeyCode::Left, KeyModifiers::NONE, &tx);
        handle_key(&mut app, KeyCode::Char('，'), KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "你好，世界");
        assert_eq!(app.input_cursor, 3);

        // Backspace removes comma; Delete removes '世'.
        handle_key(&mut app, KeyCode::Backspace, KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "你好世界");
        assert_eq!(app.input_cursor, 2);
        handle_key(&mut app, KeyCode::Delete, KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "你好界");

        // Home inserts at beginning; End moves to end.
        handle_key(&mut app, KeyCode::Home, KeyModifiers::NONE, &tx);
        handle_key(&mut app, KeyCode::Char('A'), KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "A你好界");
        handle_key(&mut app, KeyCode::End, KeyModifiers::NONE, &tx);
        handle_key(&mut app, KeyCode::Char('!'), KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "A你好界!");

        // Esc hides modal while preserving draft.
        handle_key(&mut app, KeyCode::Esc, KeyModifiers::NONE, &tx);
        assert!(!app.show_input);
        assert_eq!(app.input_buf, "A你好界!");

        // Ctrl+U clears buffer; Up recalls last_input.
        app.show_input = true;
        handle_key(&mut app, KeyCode::Char('u'), KeyModifiers::CONTROL, &tx);
        assert!(app.input_buf.is_empty());
        assert_eq!(app.input_cursor, 0);
        app.last_input = "上次文本".to_string();
        handle_key(&mut app, KeyCode::Up, KeyModifiers::NONE, &tx);
        assert_eq!(app.input_buf, "上次文本");
        assert_eq!(app.input_cursor, 4);
    }

    #[test]
    fn help_modal_is_context_aware() {
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app();
        app.show_help = true;

        app.tab = Tab::Overview;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let ov_txt = buffer_text(&term);
        assert!(!ov_txt.contains("Play selected WAV"));
        assert!(ov_txt.contains("Select voice preset"));

        app.tab = Tab::History;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hi_txt = buffer_text(&term);
        assert!(hi_txt.contains("Play selected WAV"));
        assert!(hi_txt.contains("Stop audio playback"));
    }

    #[test]
    fn local_hms_formats_valid_time() {
        let s = local_hms();
        let parts: Vec<&str> = s.split(':').collect();
        assert_eq!(parts.len(), 3, "unexpected timestamp format: {s}");
        let h: u8 = parts[0].parse().unwrap();
        let m: u8 = parts[1].parse().unwrap();
        let sec: u8 = parts[2].parse().unwrap();
        assert!(h <= 23 && m <= 59 && sec <= 59, "out-of-range time: {s}");
    }
}
