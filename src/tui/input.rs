//! Keyboard and mouse event handling for all TUI tabs and modals.

use crate::ref_store::{delete_voice_ref, load_voice_clone_ref, validate_voice_name};
use crate::server::ServerRequestLog;
use crate::tui::playback::local_timestamp_compact;
use crate::tui::state::{
    rect_contains, ActiveModal, ActiveStage, AddRefModal, AppState, ConfirmModal, EditFieldKind,
    EditFieldModal, EngineState, FilePickerFilter, FilePickerModal, FilePickerTarget,
    SettingsFocus, Tab, TextInput, CFG_ROW_COUNT, LANGS, PATH_ROW_COUNT, SERVER_CFG_ROW_COUNT,
};
use crate::tui::worker::UiCmd;
use crate::pipeline::VoiceCloneRef;
use crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};

fn handle_text_input_key(inp: &mut TextInput, code: KeyCode, mods: KeyModifiers) -> bool {
    let ctrl = mods.contains(KeyModifiers::CONTROL);
    match code {
        KeyCode::Left => inp.move_left(),
        KeyCode::Right => inp.move_right(),
        KeyCode::Home => inp.home(),
        KeyCode::End => inp.end(),
        KeyCode::Backspace => inp.backspace(),
        KeyCode::Delete => inp.delete(),
        KeyCode::Char('a') if ctrl => inp.home(),
        KeyCode::Char('e') if ctrl => inp.end(),
        KeyCode::Char('u') if ctrl => inp.clear_to_start(),
        KeyCode::Char('k') if ctrl => inp.clear_to_end(),
        KeyCode::Char('w') if ctrl => inp.delete_prev_word(),
        KeyCode::Char(c) if !ctrl => inp.insert_char(c),
        _ => return false,
    }
    true
}

pub(crate) fn trigger_load_engine(app: &mut AppState, cmd_tx: &mpsc::Sender<UiCmd>) {
    let (Some(model), Some(codec)) = (app.model_path.clone(), app.codec_path.clone()) else {
        app.last_error = Some("Both Talker GGUF and Codec GGUF paths are required".to_string());
        app.tab = Tab::Settings;
        return;
    };
    if !model.is_file() {
        app.last_error = Some(format!("Talker GGUF not found: {}", model.display()));
        app.tab = Tab::Settings;
        return;
    }
    if !codec.is_file() {
        app.last_error = Some(format!("Codec GGUF not found: {}", codec.display()));
        app.tab = Tab::Settings;
        return;
    }
    if app.active_job.is_some() || app.ref_extract_phase.is_some() {
        app.last_error = Some("Wait for active job to finish before reloading engine".to_string());
        return;
    }
    if app.server.is_some() {
        app.stop_embedded_server_for_reload();
        app.restart_server_after_reload = true;
    }
    app.engine_state = EngineState::Loading;
    app.server_meta = None;
    app.last_error = None;
    app.status_line = format!("Loading {} + {} ...", model.display(), codec.display());
    app.mark_config_dirty();
    let _ = cmd_tx.send(UiCmd::LoadEngine {
        model,
        codec,
        device: app.device_id,
        max_seq_len: app.max_seq_len,
    });
}

impl AppState {
    pub(crate) fn stop_embedded_server_for_reload(&mut self) {
        if let Some(mut h) = self.server.take() {
            h.stop();
        }
        self.server_snapshot = None;
    }

    pub(crate) fn start_embedded_server(
        &mut self,
        cmd_tx: &mpsc::Sender<UiCmd>,
        worker_busy: &Arc<AtomicBool>,
        log_tx: &mpsc::Sender<ServerRequestLog>,
    ) {
        if self.server.is_some() {
            return;
        }
        let Some(meta) = self.server_meta.clone() else {
            self.last_error = Some("Load models before starting the HTTP server".to_string());
            return;
        };
        let opts = crate::server::EmbeddedServerOptions {
            host: self.server_cfg.host.clone(),
            port: self.server_cfg.port,
            ref_dir: self.ref_dir.clone(),
            default_voice: self.server_cfg.default_voice.clone(),
            api_key: self.server_cfg.api_key.clone(),
            stream_chunk_frames: self.server_cfg.stream_chunk_frames,
        };
        let tx = cmd_tx.clone();
        let dispatch = Arc::new(move |job| tx.send(UiCmd::HttpJob(job)).is_ok());
        match crate::server::EmbeddedServerHandle::start(
            opts,
            meta,
            dispatch,
            Arc::clone(worker_busy),
            log_tx.clone(),
        ) {
            Ok(handle) => {
                let addr = handle.bind_addr().to_string();
                self.server = Some(handle);
                self.refresh_server_snapshot();
                self.last_error = None;
                self.status_line = format!("HTTP server started on http://{addr}");
            }
            Err(err) => {
                self.last_error = Some(format!("server start failed: {err:#}"));
                self.status_line = "Failed to start HTTP server".to_string();
            }
        }
    }

    pub(crate) fn toggle_embedded_server(
        &mut self,
        cmd_tx: &mpsc::Sender<UiCmd>,
        worker_busy: &Arc<AtomicBool>,
        log_tx: &mpsc::Sender<ServerRequestLog>,
    ) {
        if let Some(mut h) = self.server.take() {
            h.stop();
            self.server_snapshot = None;
            self.restart_server_after_reload = false;
            self.status_line = "HTTP server stopped".to_string();
        } else {
            self.start_embedded_server(cmd_tx, worker_busy, log_tx);
        }
    }
}

fn submit_synth(app: &mut AppState, cmd_tx: &mpsc::Sender<UiCmd>) {
    let text = app.input.buf.trim().to_string();
    if text.is_empty() {
        app.modal = ActiveModal::None;
        return;
    }
    if !app.engine_ready() {
        app.last_error = Some("engine is not loaded yet".to_string());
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
    let out_path = app
        .out_dir
        .join(format!("tts_{job_id:04}_{}.wav", local_timestamp_compact()));
    let mut sampling = app.sampling.clone();
    sampling.seed = app.effective_seed();

    app.last_error = None;
    app.status_line = format!(
        "Queued job #{job_id} ({voice_name}, seed={})",
        sampling.seed
    );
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
        sampling,
        out_path,
    });
    app.last_input = text;
    app.input.clear();
    app.modal = ActiveModal::None;
}

fn open_file_picker_for_path(app: &mut AppState, target: FilePickerTarget, filter: FilePickerFilter) {
    let start_dir = match &target {
        FilePickerTarget::TalkerModel => app
            .model_path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|d| d.is_dir())
            .map(|d| d.to_path_buf()),
        FilePickerTarget::CodecModel => app
            .codec_path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|d| d.is_dir())
            .map(|d| d.to_path_buf())
            .or_else(|| {
                app.model_path
                    .as_ref()
                    .and_then(|p| p.parent())
                    .filter(|d| d.is_dir())
                    .map(|d| d.to_path_buf())
            }),
        FilePickerTarget::AddRefWav(ref add_m) => {
            let p = PathBuf::from(add_m.wav_path.buf.trim());
            p.parent()
                .filter(|d| !d.as_os_str().is_empty() && d.is_dir())
                .map(|d| d.to_path_buf())
        }
    }
    .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    app.modal = ActiveModal::FilePicker(FilePickerModal::new(target, filter, start_dir));
}

fn apply_picker_selection(app: &mut AppState, target: FilePickerTarget, path: PathBuf) {
    match target {
        FilePickerTarget::TalkerModel => {
            app.model_path = Some(path.clone());
            app.mark_config_dirty();
            app.status_line = format!("Talker set to {} ([L] to load)", path.display());
            app.modal = ActiveModal::None;
        }
        FilePickerTarget::CodecModel => {
            app.codec_path = Some(path.clone());
            app.mark_config_dirty();
            app.status_line = format!("Codec set to {} ([L] to load)", path.display());
            app.modal = ActiveModal::None;
        }
        FilePickerTarget::AddRefWav(mut add_m) => {
            add_m.wav_path.set_text(path.display().to_string());
            add_m.error = None;
            add_m.focus = if add_m.name.buf.trim().is_empty() {
                0
            } else {
                2
            };
            app.modal = ActiveModal::AddRef(*add_m);
        }
    }
}

fn cancel_file_picker(app: &mut AppState, target: FilePickerTarget) {
    match target {
        FilePickerTarget::AddRefWav(add_m) => {
            app.modal = ActiveModal::AddRef(*add_m);
        }
        _ => {
            app.modal = ActiveModal::None;
        }
    }
}

fn open_edit_field(app: &mut AppState, kind: EditFieldKind) {
    let initial = match kind {
        EditFieldKind::RefDir => app.ref_dir.display().to_string(),
        EditFieldKind::OutDir => app.out_dir.display().to_string(),
        EditFieldKind::SeedValue => format!("{}", app.sampling.seed),
        EditFieldKind::ServerHost => app.server_cfg.host.clone(),
        EditFieldKind::ServerPort => format!("{}", app.server_cfg.port),
        EditFieldKind::ServerDefaultVoice => {
            app.server_cfg.default_voice.clone().unwrap_or_default()
        }
        EditFieldKind::ServerApiKey => app.server_cfg.api_key.clone().unwrap_or_default(),
    };
    app.modal = ActiveModal::EditField(EditFieldModal {
        kind,
        input: TextInput::with_text(initial),
        error: None,
    });
}

fn apply_edit_field(app: &mut AppState, mut m: EditFieldModal) {
    let val = m.input.buf.trim().to_string();
    match m.kind {
        EditFieldKind::RefDir => {
            if val.is_empty() {
                m.error = Some("ref dir cannot be empty".to_string());
                app.modal = ActiveModal::EditField(m);
                return;
            }
            app.ref_dir = PathBuf::from(val);
            app.mark_config_dirty();
            app.rescan_voices();
        }
        EditFieldKind::OutDir => {
            if val.is_empty() {
                m.error = Some("out dir cannot be empty".to_string());
                app.modal = ActiveModal::EditField(m);
                return;
            }
            let p = PathBuf::from(val);
            let _ = std::fs::create_dir_all(&p);
            app.out_dir = p;
            app.mark_config_dirty();
            app.status_line = format!("Out Dir set to {}", app.out_dir.display());
        }
        EditFieldKind::SeedValue => match val.parse::<u64>() {
            Ok(seed) => {
                app.sampling.seed = seed;
                app.random_seed = false;
                app.sampling_dirty = true;
                app.mark_config_dirty();
                app.status_line = format!("Seed set to {seed} (Fixed)");
            }
            Err(_) => {
                m.error = Some("enter a valid non-negative integer (u64)".to_string());
                app.modal = ActiveModal::EditField(m);
                return;
            }
        },
        EditFieldKind::ServerHost => {
            if val.is_empty() {
                m.error = Some("host cannot be empty".to_string());
                app.modal = ActiveModal::EditField(m);
                return;
            }
            app.server_cfg.host = val;
            app.mark_config_dirty();
            app.status_line = format!("Server host set to {}", app.server_cfg.host);
        }
        EditFieldKind::ServerPort => match val.parse::<u16>() {
            Ok(port) if port >= 1 => {
                app.server_cfg.port = port;
                app.mark_config_dirty();
                app.status_line = format!("Server port set to {port}");
            }
            _ => {
                m.error = Some("port must be between 1 and 65535".to_string());
                app.modal = ActiveModal::EditField(m);
                return;
            }
        },
        EditFieldKind::ServerDefaultVoice => {
            app.server_cfg.default_voice = if val.is_empty() { None } else { Some(val) };
            app.mark_config_dirty();
            app.status_line = "Updated server default voice".to_string();
        }
        EditFieldKind::ServerApiKey => {
            app.server_cfg.api_key = if val.is_empty() { None } else { Some(val) };
            app.mark_config_dirty();
            app.status_line = if app.server_cfg.api_key.is_some() {
                "Server Bearer auth enabled".to_string()
            } else {
                "Server Bearer auth disabled".to_string()
            };
        }
    }
    app.modal = ActiveModal::None;
}

pub(crate) fn handle_key(
    app: &mut AppState,
    code: KeyCode,
    mods: KeyModifiers,
    cmd_tx: &mpsc::Sender<UiCmd>,
    worker_busy: &Arc<AtomicBool>,
    log_tx: &mpsc::Sender<ServerRequestLog>,
) {
    if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
        app.should_quit = true;
        return;
    }

    // Handle active modal first (mutually exclusive).
    match std::mem::replace(&mut app.modal, ActiveModal::None) {
        ActiveModal::None => {}
        ActiveModal::SynthInput => {
            let ctrl = mods.contains(KeyModifiers::CONTROL);
            match code {
                KeyCode::Esc => {
                    // Hide while preserving draft.
                }
                KeyCode::Tab => {
                    app.lang_idx = (app.lang_idx + 1) % LANGS.len();
                    app.mark_config_dirty();
                    app.modal = ActiveModal::SynthInput;
                }
                KeyCode::Char('r') if ctrl => {
                    app.random_seed = !app.random_seed;
                    app.mark_config_dirty();
                    app.modal = ActiveModal::SynthInput;
                }
                KeyCode::Char('p') if ctrl => {
                    app.auto_play = !app.auto_play;
                    app.mark_config_dirty();
                    app.modal = ActiveModal::SynthInput;
                }
                KeyCode::Up => {
                    if app.input.buf.is_empty() && !app.last_input.is_empty() {
                        app.input.set_text(app.last_input.clone());
                    }
                    app.modal = ActiveModal::SynthInput;
                }
                KeyCode::Enter => {
                    app.modal = ActiveModal::SynthInput;
                    submit_synth(app, cmd_tx);
                }
                _ => {
                    let _ = handle_text_input_key(&mut app.input, code, mods);
                    app.modal = ActiveModal::SynthInput;
                }
            }
            return;
        }
        ActiveModal::AddRef(mut m) => {
            let ctrl = mods.contains(KeyModifiers::CONTROL);
            match code {
                KeyCode::Esc => {
                    // Close modal
                }
                KeyCode::Tab | KeyCode::Down => {
                    m.focus = (m.focus + 1) % 3;
                    app.modal = ActiveModal::AddRef(m);
                }
                KeyCode::BackTab | KeyCode::Up => {
                    m.focus = (m.focus + 2) % 3;
                    app.modal = ActiveModal::AddRef(m);
                }
                KeyCode::Char('o') if ctrl => {
                    open_file_picker_for_path(
                        app,
                        FilePickerTarget::AddRefWav(Box::new(m)),
                        FilePickerFilter::Wav,
                    );
                }
                KeyCode::Enter => {
                    let name = m.name.buf.trim().to_string();
                    let wav_str = m.wav_path.buf.trim().to_string();
                    let transcript = m.transcript.buf.trim().to_string();
                    if let Err(e) = validate_voice_name(&name) {
                        m.error = Some(e.to_string());
                        m.focus = 0;
                        app.modal = ActiveModal::AddRef(m);
                        return;
                    }
                    let wav_path = PathBuf::from(&wav_str);
                    if wav_str.is_empty() || !wav_path.is_file() {
                        m.error = Some("valid WAV file path is required (Ctrl+O to browse)".to_string());
                        m.focus = 1;
                        app.modal = ActiveModal::AddRef(m);
                        return;
                    }
                    if transcript.is_empty() {
                        m.error = Some("reference transcript cannot be empty".to_string());
                        m.focus = 2;
                        app.modal = ActiveModal::AddRef(m);
                        return;
                    }
                    let (Some(model), Some(codec)) = (app.model_path.clone(), app.codec_path.clone()) else {
                        m.error = Some("configure Talker & Codec GGUF paths in [4] Settings first".to_string());
                        app.modal = ActiveModal::AddRef(m);
                        return;
                    };
                    if app.active_job.is_some() || app.ref_extract_phase.is_some() {
                        m.error = Some("engine worker is busy; please wait".to_string());
                        app.modal = ActiveModal::AddRef(m);
                        return;
                    }
                    app.ref_extract_phase = Some("QUEUED".to_string());
                    app.last_error = None;
                    app.status_line = format!("Extracting voice preset '{name}'...");
                    let _ = cmd_tx.send(UiCmd::ExtractRef {
                        name,
                        wav_path,
                        ref_text: transcript,
                        model,
                        codec,
                        ref_dir: app.ref_dir.clone(),
                        device: app.device_id,
                    });
                }
                _ => {
                    let _ = handle_text_input_key(m.active_input_mut(), code, mods);
                    m.error = None;
                    app.modal = ActiveModal::AddRef(m);
                }
            }
            return;
        }
        ActiveModal::FilePicker(mut m) => {
            if m.manual_mode {
                match code {
                    KeyCode::Esc | KeyCode::Tab => {
                        m.manual_mode = false;
                        m.error = None;
                        app.modal = ActiveModal::FilePicker(m);
                    }
                    KeyCode::Enter => {
                        let p = PathBuf::from(m.manual_input.buf.trim());
                        if p.is_dir() {
                            m.dir = p;
                            m.manual_mode = false;
                            m.reload_entries();
                            app.modal = ActiveModal::FilePicker(m);
                        } else if p.is_file() {
                            apply_picker_selection(app, m.target, p);
                        } else {
                            m.error = Some(format!("path not found: {}", p.display()));
                            app.modal = ActiveModal::FilePicker(m);
                        }
                    }
                    _ => {
                        let _ = handle_text_input_key(&mut m.manual_input, code, mods);
                        m.error = None;
                        app.modal = ActiveModal::FilePicker(m);
                    }
                }
                return;
            }
            match code {
                KeyCode::Esc => cancel_file_picker(app, m.target),
                KeyCode::Tab | KeyCode::Char('e') | KeyCode::Char('E') => {
                    m.manual_mode = true;
                    m.manual_input.set_text(m.dir.display().to_string());
                    m.error = None;
                    app.modal = ActiveModal::FilePicker(m);
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    m.move_sel(-1);
                    app.modal = ActiveModal::FilePicker(m);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    m.move_sel(1);
                    app.modal = ActiveModal::FilePicker(m);
                }
                KeyCode::Backspace => {
                    if let Some(parent) = m.dir.parent().map(|p| p.to_path_buf()) {
                        m.dir = parent;
                        m.idx = 0;
                        m.reload_entries();
                    }
                    app.modal = ActiveModal::FilePicker(m);
                }
                KeyCode::Enter => {
                    if let Some(entry) = m.entries.get(m.idx).cloned() {
                        if entry.is_dir {
                            m.dir = entry.path;
                            m.idx = 0;
                            m.reload_entries();
                            app.modal = ActiveModal::FilePicker(m);
                        } else {
                            apply_picker_selection(app, m.target, entry.path);
                        }
                    } else {
                        app.modal = ActiveModal::FilePicker(m);
                    }
                }
                _ => {
                    app.modal = ActiveModal::FilePicker(m);
                }
            }
            return;
        }
        ActiveModal::EditField(mut m) => {
            match code {
                KeyCode::Esc => {}
                KeyCode::Enter => apply_edit_field(app, m),
                _ => {
                    let _ = handle_text_input_key(&mut m.input, code, mods);
                    m.error = None;
                    app.modal = ActiveModal::EditField(m);
                }
            }
            return;
        }
        ActiveModal::Confirm(m) => {
            match code {
                KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {}
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => match m {
                    ConfirmModal::DeleteVoice { name } => match delete_voice_ref(&app.ref_dir, &name) {
                        Ok(n) => {
                            app.rescan_voices();
                            app.mark_config_dirty();
                            app.status_line = format!("Deleted voice '{name}' ({n} files)");
                        }
                        Err(e) => {
                            app.last_error = Some(format!("delete voice failed: {e}"));
                        }
                    },
                    ConfirmModal::DeleteHistory {
                        idx,
                        file_exists,
                        path,
                    } => {
                        if idx < app.history.len() {
                            if file_exists {
                                let _ = std::fs::remove_file(&path);
                            }
                            app.history.remove(idx);
                            if app.history_idx >= app.history.len() {
                                app.history_idx = app.history.len().saturating_sub(1);
                            }
                            let _ = app.save_history_now();
                            app.status_line = if file_exists {
                                format!("Deleted record and WAV: {}", path.display())
                            } else {
                                "Removed history record".to_string()
                            };
                        }
                    }
                    ConfirmModal::ClearHistory => {
                        app.history.clear();
                        app.history_idx = 0;
                        app.history_scroll = 0;
                        let _ = app.save_history_now();
                        app.status_line = "Cleared history records".to_string();
                    }
                },
                KeyCode::Char('r') | KeyCode::Char('R') => {
                    if let ConfirmModal::DeleteHistory { idx, .. } = m {
                        if idx < app.history.len() {
                            app.history.remove(idx);
                            if app.history_idx >= app.history.len() {
                                app.history_idx = app.history.len().saturating_sub(1);
                            }
                            let _ = app.save_history_now();
                            app.status_line = "Removed history record (kept WAV file)".to_string();
                        }
                    }
                }
                _ => {
                    app.modal = ActiveModal::Confirm(m);
                }
            }
            return;
        }
        ActiveModal::Help => {
            if !matches!(
                code,
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Char('Q')
            ) {
                app.modal = ActiveModal::Help;
            }
            return;
        }
    }

    // Normal mode (no modal open).
    match code {
        KeyCode::Char('q') | KeyCode::Char('Q') => app.should_quit = true,
        KeyCode::Char('1') => app.tab = Tab::Overview,
        KeyCode::Char('2') => app.tab = Tab::History,
        KeyCode::Char('3') => app.tab = Tab::Server,
        KeyCode::Char('4') => app.tab = Tab::Settings,
        KeyCode::Char('?') => app.modal = ActiveModal::Help,
        KeyCode::Char('i') | KeyCode::Char('I') => {
            app.modal = ActiveModal::SynthInput;
            app.last_error = None;
        }
        KeyCode::Char('r') | KeyCode::Char('R') => app.rescan_voices(),
        KeyCode::Char('s') | KeyCode::Char('S') => {
            let _ = app.stop_playback();
        }
        KeyCode::Tab if app.tab == Tab::Settings => {
            app.settings_focus = match app.settings_focus {
                SettingsFocus::Paths => SettingsFocus::Sampling,
                SettingsFocus::Sampling => SettingsFocus::Paths,
            };
        }
        KeyCode::Up | KeyCode::Char('k') => match app.tab {
            Tab::Overview => app.move_voice(-1),
            Tab::History => app.move_history(-1),
            Tab::Server => app.move_server_cfg(-1),
            Tab::Settings => match app.settings_focus {
                SettingsFocus::Paths => app.move_paths(-1),
                SettingsFocus::Sampling => app.move_cfg(-1),
            },
        },
        KeyCode::Down | KeyCode::Char('j') => match app.tab {
            Tab::Overview => app.move_voice(1),
            Tab::History => app.move_history(1),
            Tab::Server => app.move_server_cfg(1),
            Tab::Settings => match app.settings_focus {
                SettingsFocus::Paths => app.move_paths(1),
                SettingsFocus::Sampling => app.move_cfg(1),
            },
        },
        KeyCode::Left | KeyCode::Char('h') | KeyCode::Char('-') => match app.tab {
            Tab::Settings => match app.settings_focus {
                SettingsFocus::Paths => app.adjust_path_setting(app.path_idx, -1),
                SettingsFocus::Sampling => {
                    let mult = if mods.contains(KeyModifiers::SHIFT) && app.cfg_idx == 7 {
                        100
                    } else {
                        1
                    };
                    app.adjust_sampling(app.cfg_idx, -1, mult);
                }
            },
            Tab::Server => app.adjust_server_cfg(app.server_cfg_idx, -1),
            _ => {}
        },
        KeyCode::Right | KeyCode::Char('l') | KeyCode::Char('+') | KeyCode::Char('=') => {
            // Note: 'l' / 'L' in Settings loads engine when lowercase? Keep L uppercase/lowercase safe:
            if app.tab == Tab::Settings && code == KeyCode::Char('l') {
                match app.settings_focus {
                    SettingsFocus::Paths => app.adjust_path_setting(app.path_idx, 1),
                    SettingsFocus::Sampling => app.adjust_sampling(app.cfg_idx, 1, 1),
                }
            } else {
                match app.tab {
                    Tab::Settings => match app.settings_focus {
                        SettingsFocus::Paths => app.adjust_path_setting(app.path_idx, 1),
                        SettingsFocus::Sampling => {
                            let mult = if mods.contains(KeyModifiers::SHIFT) && app.cfg_idx == 7 {
                                100
                            } else {
                                1
                            };
                            app.adjust_sampling(app.cfg_idx, 1, mult);
                        }
                    },
                    Tab::Server => app.adjust_server_cfg(app.server_cfg_idx, 1),
                    _ => {}
                }
            }
        }
        KeyCode::Char('L') if app.tab == Tab::Settings => {
            trigger_load_engine(app, cmd_tx);
        }
        KeyCode::Char('f') | KeyCode::Char('F') if app.tab == Tab::Settings => {
            app.auto_scan_gguf();
        }
        KeyCode::Char('w') | KeyCode::Char('W') if app.tab == Tab::Settings => {
            app.save_portable_config();
        }
        KeyCode::Char('x') | KeyCode::Char('X') if app.tab == Tab::Settings => {
            app.reset_sampling();
        }
        KeyCode::Char('a') | KeyCode::Char('A') if app.tab == Tab::Overview => {
            app.modal = ActiveModal::AddRef(AddRefModal::new());
            app.last_error = None;
        }
        KeyCode::Char('d') | KeyCode::Char('D') if app.tab == Tab::Overview => {
            if app.voice_idx > 0 {
                let name = app.selected_voice_name();
                if name != "(none)" {
                    app.modal = ActiveModal::Confirm(ConfirmModal::DeleteVoice { name });
                }
            }
        }
        KeyCode::Char('p') | KeyCode::Char('P') if app.tab == Tab::Overview => {
            if let Some(path) = app.history.last().map(|j| j.out_path.clone()) {
                app.start_playback(&path);
            }
        }
        KeyCode::Char('t') | KeyCode::Char('T') if app.tab == Tab::Server => {
            app.toggle_embedded_server(cmd_tx, worker_busy, log_tx);
        }
        KeyCode::Char(' ') => {
            if app.tab == Tab::Settings
                && app.settings_focus == SettingsFocus::Sampling
                && matches!(app.cfg_idx, 0 | 6 | 8)
            {
                app.adjust_sampling(app.cfg_idx, 1, 1);
            } else if app.tab == Tab::Server && app.server_cfg_idx == 5 {
                app.adjust_server_cfg(5, 1);
            } else if app.is_playing() {
                app.stop_playback();
            }
        }
        KeyCode::Enter => match app.tab {
            Tab::Overview => {
                app.mark_config_dirty();
                app.status_line = format!("Active voice set to '{}'", app.selected_voice_name());
            }
            Tab::History => {
                if let Some(path) = app.history.get(app.history_idx).map(|j| j.out_path.clone()) {
                    app.start_playback(&path);
                }
            }
            Tab::Server => match app.server_cfg_idx {
                0 => open_edit_field(app, EditFieldKind::ServerHost),
                1 => open_edit_field(app, EditFieldKind::ServerPort),
                2 => open_edit_field(app, EditFieldKind::ServerDefaultVoice),
                3 => open_edit_field(app, EditFieldKind::ServerApiKey),
                4 => app.adjust_server_cfg(4, 1),
                5 => app.adjust_server_cfg(5, 1),
                _ => {}
            },
            Tab::Settings => match app.settings_focus {
                SettingsFocus::Paths => match app.path_idx {
                    0 => open_file_picker_for_path(
                        app,
                        FilePickerTarget::TalkerModel,
                        FilePickerFilter::GgufTalker,
                    ),
                    1 => open_file_picker_for_path(
                        app,
                        FilePickerTarget::CodecModel,
                        FilePickerFilter::GgufCodec,
                    ),
                    2 => open_edit_field(app, EditFieldKind::RefDir),
                    3 => open_edit_field(app, EditFieldKind::OutDir),
                    4 | 5 => app.adjust_path_setting(app.path_idx, 1),
                    _ => {}
                },
                SettingsFocus::Sampling => match app.cfg_idx {
                    0 | 6 | 8 => app.adjust_sampling(app.cfg_idx, 1, 1),
                    7 => open_edit_field(app, EditFieldKind::SeedValue),
                    _ => app.adjust_sampling(app.cfg_idx, 1, 1),
                },
            },
        },
        KeyCode::Char('p') | KeyCode::Char('P') if app.tab == Tab::History => {
            if let Some(path) = app.history.get(app.history_idx).map(|j| j.out_path.clone()) {
                app.start_playback(&path);
            }
        }
        KeyCode::Char('u') | KeyCode::Char('U') if app.tab == Tab::History => {
            if let Some(rec) = app.history.get(app.history_idx).cloned() {
                app.input.set_text(rec.text);
                if let Some(li) = LANGS
                    .iter()
                    .position(|l| l.eq_ignore_ascii_case(&rec.lang))
                {
                    app.lang_idx = li;
                }
                if rec.voice == "(none)" {
                    app.voice_idx = 0;
                } else if let Some(vi) = app.voices.iter().position(|v| v.name == rec.voice) {
                    app.voice_idx = vi + 1;
                }
                app.modal = ActiveModal::SynthInput;
                app.status_line = format!("Reused job #{} into input box", rec.id);
            }
        }
        KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Delete if app.tab == Tab::History => {
            if let Some(rec) = app.history.get(app.history_idx) {
                let path = rec.out_path.clone();
                let file_exists = path.is_file();
                app.modal = ActiveModal::Confirm(ConfirmModal::DeleteHistory {
                    idx: app.history_idx,
                    file_exists,
                    path,
                });
            }
        }
        KeyCode::Char('c') | KeyCode::Char('C') if app.tab == Tab::History => {
            if !app.history.is_empty() {
                app.modal = ActiveModal::Confirm(ConfirmModal::ClearHistory);
            }
        }
        _ => {}
    }
}

pub(crate) fn handle_mouse(
    app: &mut AppState,
    me: MouseEvent,
    cmd_tx: &mpsc::Sender<UiCmd>,
    worker_busy: &Arc<AtomicBool>,
    log_tx: &mpsc::Sender<ServerRequestLog>,
) {
    match &app.modal {
        ActiveModal::Help => {
            if matches!(me.kind, MouseEventKind::Down(MouseButton::Left)) {
                app.modal = ActiveModal::None;
            }
            return;
        }
        ActiveModal::FilePicker(_) => {
            if matches!(me.kind, MouseEventKind::Down(MouseButton::Left))
                && rect_contains(app.hit.picker_list, me.column, me.row)
            {
                if let ActiveModal::FilePicker(mut m) =
                    std::mem::replace(&mut app.modal, ActiveModal::None)
                {
                    if !m.manual_mode {
                        let idx = m.scroll + (me.row - app.hit.picker_list.y) as usize;
                        if let Some(entry) = m.entries.get(idx).cloned() {
                            if entry.is_dir {
                                m.dir = entry.path;
                                m.idx = 0;
                                m.reload_entries();
                                app.modal = ActiveModal::FilePicker(m);
                            } else {
                                apply_picker_selection(app, m.target, entry.path);
                            }
                        } else {
                            app.modal = ActiveModal::FilePicker(m);
                        }
                    } else {
                        app.modal = ActiveModal::FilePicker(m);
                    }
                }
            }
            return;
        }
        ActiveModal::None => {}
        _ => return,
    }

    match me.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            if rect_contains(app.hit.tab_overview, me.column, me.row) {
                app.tab = Tab::Overview;
            } else if rect_contains(app.hit.tab_history, me.column, me.row) {
                app.tab = Tab::History;
            } else if rect_contains(app.hit.tab_server, me.column, me.row) {
                app.tab = Tab::Server;
            } else if rect_contains(app.hit.tab_settings, me.column, me.row) {
                app.tab = Tab::Settings;
            } else if app.tab == Tab::Overview
                && rect_contains(app.hit.voice_list, me.column, me.row)
            {
                let idx = app.voice_scroll + (me.row - app.hit.voice_list.y) as usize;
                if idx <= app.voices.len() {
                    app.voice_idx = idx;
                    app.mark_config_dirty();
                    app.status_line =
                        format!("Active voice set to '{}'", app.selected_voice_name());
                }
            } else if app.tab == Tab::History
                && rect_contains(app.hit.history_list, me.column, me.row)
            {
                let idx = app.history_scroll + ((me.row - app.hit.history_list.y) as usize) / 2;
                if idx < app.history.len() {
                    app.history_idx = idx;
                }
            } else if app.tab == Tab::Server {
                if rect_contains(app.hit.server_toggle, me.column, me.row) {
                    app.toggle_embedded_server(cmd_tx, worker_busy, log_tx);
                } else if rect_contains(app.hit.server_cfg_list, me.column, me.row) {
                    let idx = (me.row - app.hit.server_cfg_list.y) as usize;
                    if idx < SERVER_CFG_ROW_COUNT {
                        app.server_cfg_idx = idx;
                    }
                }
            } else if app.tab == Tab::Settings {
                if rect_contains(app.hit.path_panel, me.column, me.row) {
                    app.settings_focus = SettingsFocus::Paths;
                    if rect_contains(app.hit.path_list, me.column, me.row) {
                        let idx = (me.row - app.hit.path_list.y) as usize;
                        if idx < PATH_ROW_COUNT {
                            app.path_idx = idx;
                        }
                    }
                } else if rect_contains(app.hit.cfg_panel, me.column, me.row) {
                    app.settings_focus = SettingsFocus::Sampling;
                    if rect_contains(app.hit.cfg_list, me.column, me.row) {
                        let idx = (me.row - app.hit.cfg_list.y) as usize;
                        if idx < CFG_ROW_COUNT {
                            app.cfg_idx = idx;
                            // Fixed layout: [16..19] "[-]" | [19..35] value | [35..38] "[+]"
                            let rel_x = me.column - app.hit.cfg_list.x;
                            if (16..19).contains(&rel_x) {
                                app.adjust_sampling(idx, -1, 1);
                            } else if (35..38).contains(&rel_x) {
                                app.adjust_sampling(idx, 1, 1);
                            } else if matches!(idx, 0 | 6 | 8) && (19..35).contains(&rel_x) {
                                app.adjust_sampling(idx, 1, 1);
                            }
                        }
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
            } else if app.tab == Tab::Server
                && rect_contains(app.hit.server_cfg_list, me.column, me.row)
            {
                app.move_server_cfg(-1);
            } else if app.tab == Tab::Settings {
                if rect_contains(app.hit.path_panel, me.column, me.row) {
                    app.move_paths(-1);
                } else if rect_contains(app.hit.cfg_panel, me.column, me.row) {
                    app.move_cfg(-1);
                }
            }
        }
        MouseEventKind::ScrollDown => {
            if app.tab == Tab::Overview && rect_contains(app.hit.voice_list, me.column, me.row) {
                app.move_voice(1);
            } else if app.tab == Tab::History
                && rect_contains(app.hit.history_list, me.column, me.row)
            {
                app.move_history(1);
            } else if app.tab == Tab::Server
                && rect_contains(app.hit.server_cfg_list, me.column, me.row)
            {
                app.move_server_cfg(1);
            } else if app.tab == Tab::Settings {
                if rect_contains(app.hit.path_panel, me.column, me.row) {
                    app.move_paths(1);
                } else if rect_contains(app.hit.cfg_panel, me.column, me.row) {
                    app.move_cfg(1);
                }
            }
        }
        _ => {}
    }
}
