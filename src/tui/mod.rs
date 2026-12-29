//! Interactive terminal UI (`qwentts-rs` default / `qwentts-rs tui`) built with `ratatui` + `crossterm`.

mod input;
mod playback;
mod render;
mod state;
mod worker;

use crate::config::{AppConfig, ConfigLocation};
use crate::pipeline::SynthesizeEvent;
use crate::server::ServerRequestLog;
use anyhow::Result;
use clap::Args;
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use input::{handle_key, handle_mouse, trigger_load_engine};
use playback::{local_offset, read_host_rss_bytes};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use render::draw_ui;
use state::{AppState, EngineState};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use worker::{spawn_engine_worker, UiCmd, UiEvent};

#[derive(Debug, Clone, Default, Args)]
pub struct TuiArgs {
    /// Override talker GGUF model path for this session
    #[arg(short, long)]
    pub model: Option<PathBuf>,

    /// Override 12 Hz codec GGUF model path for this session
    #[arg(short, long)]
    pub codec: Option<PathBuf>,

    /// Override directory containing voice presets (<name>.{spk,rvq,txt})
    #[arg(long)]
    pub ref_dir: Option<PathBuf>,

    /// Override output directory for generated WAV files
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// Override CUDA device index for this session
    #[arg(long)]
    pub device: Option<usize>,

    /// Override maximum Talker KV-cache sequence length for this session
    #[arg(long)]
    pub max_seq_len: Option<usize>,
}

impl TuiArgs {
    pub fn has_overrides(&self) -> bool {
        self.model.is_some()
            || self.codec.is_some()
            || self.ref_dir.is_some()
            || self.out_dir.is_some()
            || self.device.is_some()
            || self.max_seq_len.is_some()
    }
}

fn drain_events(
    app: &mut AppState,
    evt_rx: &mpsc::Receiver<UiEvent>,
    cmd_tx: &mpsc::Sender<UiCmd>,
    worker_busy: &Arc<AtomicBool>,
    log_tx: &mpsc::Sender<ServerRequestLog>,
) {
    while let Ok(ev) = evt_rx.try_recv() {
        match ev {
            UiEvent::EngineReady {
                device_name,
                model_summary,
                free_bytes,
                total_bytes,
                default_sampling,
                server_meta,
            } => {
                app.device_name = device_name;
                app.model_summary = model_summary;
                app.vram_free_bytes = free_bytes;
                app.vram_total_bytes = total_bytes;
                app.default_sampling = default_sampling.clone();
                if !app.sampling_dirty {
                    app.sampling = default_sampling;
                }
                app.server_meta = Some(server_meta);
                app.engine_state = EngineState::Ready;
                app.last_error = None;
                app.status_line = "Engine ready. Press [I] to synthesize.".to_string();

                if app.restart_server_after_reload || app.pending_auto_start_server {
                    app.restart_server_after_reload = false;
                    app.pending_auto_start_server = false;
                    app.start_embedded_server(cmd_tx, worker_busy, log_tx);
                }
            }
            UiEvent::EngineError(err) => {
                app.engine_state = EngineState::Error(err.clone());
                app.server_meta = None;
                app.restart_server_after_reload = false;
                app.pending_auto_start_server = false;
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
                        SynthesizeEvent::FrameGenerated {
                            step, elapsed_ms, ..
                        } => {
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
                let out_path = rec.out_path.clone();
                app.status_line = format!(
                    "Saved {} ({:.2}s, RTF {:.3})",
                    rec.out_path.display(),
                    rec.stats.audio_sec,
                    rec.stats.rtf
                );
                app.active_job = None;
                app.history.push(rec);
                app.history_idx = app.history.len() - 1;
                let _ = app.save_history_now();
                if app.auto_play {
                    app.start_playback(&out_path);
                }
            }
            UiEvent::JobFailed(err) => {
                app.active_job = None;
                app.last_error = Some(err);
                app.status_line = "Synthesis failed".to_string();
            }
            UiEvent::RefExtractProgress(phase) => {
                app.ref_extract_phase = Some(phase.clone());
                app.status_line = format!("Extracting reference voice: {phase}...");
            }
            UiEvent::RefExtracted {
                name,
                frames,
                audio_sec,
            } => {
                app.ref_extract_phase = None;
                app.rescan_voices();
                if let Some(vi) = app.voices.iter().position(|v| v.name == name) {
                    app.voice_idx = vi + 1;
                    app.mark_config_dirty();
                }
                app.status_line = format!(
                    "Added voice '{name}' ({audio_sec:.2}s, {frames} frames)"
                );
            }
            UiEvent::RefExtractFailed(err) => {
                app.ref_extract_phase = None;
                app.last_error = Some(err);
                app.status_line = "Reference voice extraction failed".to_string();
            }
        }
    }
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen);
}

pub fn run_tui(
    args: TuiArgs,
    app_cfg: AppConfig,
    cfg_loc: ConfigLocation,
    cfg_existed: bool,
) -> Result<()> {
    let _ = local_offset();
    let mut app = AppState::new(&args, &app_cfg, cfg_loc, cfg_existed);
    let _ = std::fs::create_dir_all(&app.out_dir);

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
    let (log_tx, log_rx) = mpsc::channel::<ServerRequestLog>();
    let worker_busy = Arc::new(AtomicBool::new(false));
    let _worker_handle = spawn_engine_worker(cmd_rx, evt_tx, Arc::clone(&worker_busy));

    if matches!(app.engine_state, EngineState::Loading) {
        trigger_load_engine(&mut app, &cmd_tx);
    }

    let mut last_poll = Instant::now();

    let res = (|| -> Result<()> {
        loop {
            app.poll_playback();
            drain_events(&mut app, &evt_rx, &cmd_tx, &worker_busy, &log_tx);
            while let Ok(entry) = log_rx.try_recv() {
                app.push_server_log(entry);
            }
            app.flush_config_if_dirty(false);

            if last_poll.elapsed() >= Duration::from_secs(2) {
                if app.engine_ready() && app.active_job.is_none() {
                    let _ = cmd_tx.send(UiCmd::PollMem);
                }
                app.host_rss_bytes = read_host_rss_bytes();
                app.refresh_server_snapshot();
                last_poll = Instant::now();
            }

            terminal.draw(|f| draw_ui(f, &mut app))?;

            if event::poll(Duration::from_millis(80))? {
                match event::read()? {
                    Event::Key(k)
                        if matches!(k.kind, KeyEventKind::Press | KeyEventKind::Repeat) =>
                    {
                        handle_key(&mut app, k.code, k.modifiers, &cmd_tx, &worker_busy, &log_tx);
                    }
                    Event::Mouse(m) => {
                        handle_mouse(&mut app, m, &cmd_tx, &worker_busy, &log_tx);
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
    app.stop_embedded_server_for_reload();
    app.flush_config_if_dirty(true);
    let _ = cmd_tx.send(UiCmd::Shutdown);
    restore_terminal();
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{load_config, ConfigSource};
    use crate::pipeline::PerfStats;
    use crate::ref_store::VoicePreset;
    use crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
    use ratatui::backend::TestBackend;
    use state::{ActiveModal, AddRefModal, ConfirmModal, FilePickerModal, FilePickerFilter, FilePickerTarget, SettingsFocus, Tab};
    use std::time::{SystemTime, UNIX_EPOCH};
    use worker::JobRecord;

    fn temp_cfg_loc(tag: &str) -> ConfigLocation {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("qwentts_rs_tui_test_{tag}_{nanos}"));
        ConfigLocation {
            path: dir.join("config.toml"),
            source: ConfigSource::ExplicitFlag,
        }
    }

    fn sample_app(tag: &str) -> AppState {
        let loc = temp_cfg_loc(tag);
        let args = TuiArgs::default();
        let cfg = AppConfig::default();
        let mut app = AppState::new(&args, &cfg, loc, false);
        app.engine_state = EngineState::Ready;
        app.tab = Tab::Overview;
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

    fn dummy_ctx() -> (
        mpsc::Sender<UiCmd>,
        Arc<AtomicBool>,
        mpsc::Sender<ServerRequestLog>,
    ) {
        let (tx, _rx) = mpsc::channel();
        let (ltx, _lrx) = mpsc::channel();
        (tx, Arc::new(AtomicBool::new(false)), ltx)
    }

    #[test]
    fn unconfigured_startup_opens_settings_tab() {
        let loc = temp_cfg_loc("unconf");
        let app = AppState::new(&TuiArgs::default(), &AppConfig::default(), loc, false);
        assert_eq!(app.tab, Tab::Settings);
        assert_eq!(app.engine_state, EngineState::Unconfigured);
    }

    #[test]
    fn render_all_four_tabs_and_modals() {
        let backend = TestBackend::new(124, 38);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app("render4");

        // Overview
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let ov = buffer_text(&term);
        assert!(ov.contains("INFERENCE"));
        assert!(ov.contains("MEMORY & SERVER"));
        assert!(ov.contains("LAST JOBS"));
        assert!(ov.contains("VOICE"));
        assert!(ov.contains("LAST SUCCESS / STAGES"));
        assert!(ov.contains("vertin1"));

        // History
        app.tab = Tab::History;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hi = buffer_text(&term);
        assert!(hi.contains("tts_0001.wav"));
        assert!(hi.contains("[missing]"));

        // Server
        app.tab = Tab::Server;
        app.push_server_log(ServerRequestLog {
            timestamp: "12:00:01".to_string(),
            method: "POST".to_string(),
            path: "/v1/audio/speech".to_string(),
            status: 200,
            detail: "voice=vertin1 wav".to_string(),
        });
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let sv = buffer_text(&term);
        assert!(sv.contains("SERVER STATUS & CONTROL"));
        assert!(sv.contains("SERVER CONFIG"));
        assert!(sv.contains("/v1/audio/speech"));

        // Settings
        app.tab = Tab::Settings;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let st = buffer_text(&term);
        assert!(st.contains("ENGINE & HARDWARE"));
        assert!(st.contains("PATHS & ENGINE"));
        assert!(st.contains("SAMPLING & PREFERENCES"));
        assert!(st.contains("Seed Mode"));
        assert!(st.contains("Auto-Play"));

        // Modals
        app.tab = Tab::Overview;
        app.modal = ActiveModal::SynthInput;
        app.input.set_text("你好世界");
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("你好世界"));

        app.modal = ActiveModal::AddRef(AddRefModal::new());
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("ADD REFERENCE VOICE"));

        app.modal = ActiveModal::FilePicker(FilePickerModal::new(
            FilePickerTarget::TalkerModel,
            FilePickerFilter::GgufTalker,
            PathBuf::from("."),
        ));
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("SELECT TALKER GGUF"));

        app.modal = ActiveModal::Confirm(ConfirmModal::DeleteVoice {
            name: "vertin1".to_string(),
        });
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        assert!(buffer_text(&term).contains("DELETE VOICE PRESET"));
    }

    #[test]
    fn mouse_click_switches_all_four_tabs() {
        let backend = TestBackend::new(124, 38);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app("tabs");
        let (tx, busy, ltx) = dummy_ctx();
        let click = |col, row| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hit = app.hit;

        handle_mouse(&mut app, click(hit.tab_history.x + 1, hit.tab_history.y), &tx, &busy, &ltx);
        assert_eq!(app.tab, Tab::History);
        handle_mouse(&mut app, click(hit.tab_server.x + 1, hit.tab_server.y), &tx, &busy, &ltx);
        assert_eq!(app.tab, Tab::Server);
        handle_mouse(&mut app, click(hit.tab_settings.x + 1, hit.tab_settings.y), &tx, &busy, &ltx);
        assert_eq!(app.tab, Tab::Settings);
        handle_mouse(&mut app, click(hit.tab_overview.x + 1, hit.tab_overview.y), &tx, &busy, &ltx);
        assert_eq!(app.tab, Tab::Overview);
    }

    #[test]
    fn settings_sampling_seed_autoplay_and_persist() {
        let backend = TestBackend::new(124, 38);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app("settings_persist");
        let cfg_path = app.config_loc.path.clone();
        let cfg_dir = cfg_path.parent().unwrap().to_path_buf();
        app.tab = Tab::Settings;
        app.settings_focus = SettingsFocus::Sampling;
        let (tx, busy, ltx) = dummy_ctx();

        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let cfg_area = app.hit.cfg_list;
        let click = |col, row| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        // Click [+] on Temperature row (row 1, col 35..38)
        handle_mouse(&mut app, click(cfg_area.x + 36, cfg_area.y + 1), &tx, &busy, &ltx);
        assert!((app.sampling.temperature - 0.95).abs() < 1e-5);

        // Click [-] on Top-K row (row 2, col 16..19)
        handle_mouse(&mut app, click(cfg_area.x + 17, cfg_area.y + 2), &tx, &busy, &ltx);
        assert_eq!(app.sampling.top_k, 45);

        // Click Seed Mode (row 6, value col 19..35) -> Random
        handle_mouse(&mut app, click(cfg_area.x + 25, cfg_area.y + 6), &tx, &busy, &ltx);
        assert!(app.random_seed);

        // Click Auto-Play (row 8, value col 19..35) -> On
        handle_mouse(&mut app, click(cfg_area.x + 25, cfg_area.y + 8), &tx, &busy, &ltx);
        assert!(app.auto_play);

        // Flush dirty config and reload from TOML to verify persistence.
        assert!(app.config_dirty_since.is_some());
        app.flush_config_if_dirty(true);
        let (loaded, _, existed) = load_config(Some(&cfg_path)).unwrap();
        assert!(existed);
        assert!((loaded.sampling.temperature - 0.95).abs() < 1e-5);
        assert_eq!(loaded.sampling.top_k, 45);
        assert!(loaded.sampling.random_seed);
        assert!(loaded.tui.auto_play);

        let _ = std::fs::remove_dir_all(&cfg_dir);
    }

    #[test]
    fn history_reuse_and_delete_confirm_flow() {
        let mut app = sample_app("hist_ops");
        let (tx, busy, ltx) = dummy_ctx();
        app.tab = Tab::History;
        app.history_idx = 0;

        // Reuse populates input modal + voice + lang
        handle_key(&mut app, KeyCode::Char('u'), KeyModifiers::NONE, &tx, &busy, &ltx);
        assert!(matches!(app.modal, ActiveModal::SynthInput));
        assert_eq!(app.input.buf, "Testing synthesis output.");
        assert_eq!(app.lang_idx, 2); // English

        // Close input, press D -> confirm -> Y removes record
        handle_key(&mut app, KeyCode::Esc, KeyModifiers::NONE, &tx, &busy, &ltx);
        handle_key(&mut app, KeyCode::Char('d'), KeyModifiers::NONE, &tx, &busy, &ltx);
        assert!(matches!(
            app.modal,
            ActiveModal::Confirm(ConfirmModal::DeleteHistory { .. })
        ));
        handle_key(&mut app, KeyCode::Char('y'), KeyModifiers::NONE, &tx, &busy, &ltx);
        assert!(app.history.is_empty());

        let _ = std::fs::remove_dir_all(app.config_loc.path.parent().unwrap());
    }

    #[test]
    fn input_modal_utf8_cursor_and_add_ref_validation() {
        let mut app = sample_app("utf8");
        let (tx, busy, ltx) = dummy_ctx();
        app.modal = ActiveModal::SynthInput;
        for c in "你好世界".chars() {
            handle_key(&mut app, KeyCode::Char(c), KeyModifiers::NONE, &tx, &busy, &ltx);
        }
        assert_eq!(app.input.buf, "你好世界");
        assert_eq!(app.input.cursor, 4);

        handle_key(&mut app, KeyCode::Left, KeyModifiers::NONE, &tx, &busy, &ltx);
        handle_key(&mut app, KeyCode::Left, KeyModifiers::NONE, &tx, &busy, &ltx);
        handle_key(&mut app, KeyCode::Char('，'), KeyModifiers::NONE, &tx, &busy, &ltx);
        assert_eq!(app.input.buf, "你好，世界");
        handle_key(&mut app, KeyCode::Backspace, KeyModifiers::NONE, &tx, &busy, &ltx);
        assert_eq!(app.input.buf, "你好世界");
        handle_key(&mut app, KeyCode::Delete, KeyModifiers::NONE, &tx, &busy, &ltx);
        assert_eq!(app.input.buf, "你好界");
        handle_key(&mut app, KeyCode::Esc, KeyModifiers::NONE, &tx, &busy, &ltx);

        // Open AddRef and submit empty -> shows validation error instead of closing
        app.modal = ActiveModal::AddRef(AddRefModal::new());
        handle_key(&mut app, KeyCode::Enter, KeyModifiers::NONE, &tx, &busy, &ltx);
        match app.modal {
            ActiveModal::AddRef(ref m) => assert!(m.error.is_some()),
            _ => panic!("expected AddRef modal to remain open with error"),
        }
    }

    #[test]
    fn help_modal_is_context_aware() {
        let backend = TestBackend::new(124, 38);
        let mut term = Terminal::new(backend).unwrap();
        let mut app = sample_app("help");
        app.modal = ActiveModal::Help;

        app.tab = Tab::Overview;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let ov = buffer_text(&term);
        assert!(ov.contains("Add new reference voice"));
        assert!(!ov.contains("Start / Stop embedded HTTP server"));

        app.tab = Tab::Server;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let sv = buffer_text(&term);
        assert!(sv.contains("Start / Stop embedded HTTP server"));
    }

    #[test]
    fn local_hms_formats_valid_time() {
        let s = playback::local_hms();
        let parts: Vec<&str> = s.split(':').collect();
        assert_eq!(parts.len(), 3, "unexpected timestamp format: {s}");
        let h: u8 = parts[0].parse().unwrap();
        let m: u8 = parts[1].parse().unwrap();
        let sec: u8 = parts[2].parse().unwrap();
        assert!(h <= 23 && m <= 59 && sec <= 59, "out-of-range time: {s}");
    }
}
