//! Ratatui rendering for all 4 tabs (`Overview`, `History`, `Server`, `Settings`) and modals.

use crate::tui::state::{
    format_mib, short_path_display, truncate_chars, ActiveModal, AddRefModal, AppState,
    ConfirmModal, EditFieldModal, EngineState, FilePickerModal, SettingsFocus, Tab, TextInput,
    CFG_ROW_COUNT, LANGS, PATH_ROW_COUNT, SERVER_CFG_ROW_COUNT,
};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;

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

fn render_text_input_spans<'a>(inp: &'a TextInput, active: bool) -> Vec<Span<'a>> {
    let base_style = Style::default()
        .fg(TEXT)
        .add_modifier(if active { Modifier::BOLD } else { Modifier::empty() });
    if !active {
        return vec![Span::styled(&inp.buf, base_style)];
    }
    let len = inp.char_len();
    let cur = inp.cursor.min(len);
    let b_cur = inp.byte_idx(cur);
    let mut spans = vec![Span::styled(&inp.buf[..b_cur], base_style)];
    if cur < len {
        let b_next = inp.byte_idx(cur + 1);
        spans.push(Span::styled(
            &inp.buf[b_cur..b_next],
            Style::default().fg(BG).bg(MINT).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(&inp.buf[b_next..], base_style));
    } else {
        spans.push(Span::styled("█", Style::default().fg(MINT)));
    }
    spans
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

    let t1 = " 1 Overview ";
    let t2 = " 2 History ";
    let t3 = " 3 Server ";
    let t4 = " 4 Settings ";
    let x0 = area.x.saturating_add(14); // " QWENTTS-RS " (12) + "│ " (2)
    let w1 = t1.len() as u16;
    let w2 = t2.len() as u16;
    let w3 = t3.len() as u16;
    let w4 = t4.len() as u16;
    app.hit.tab_overview = Rect::new(x0, area.y, w1, 1);
    app.hit.tab_history = Rect::new(x0 + w1 + 1, area.y, w2, 1);
    app.hit.tab_server = Rect::new(x0 + w1 + 1 + w2 + 1, area.y, w3, 1);
    app.hit.tab_settings = Rect::new(x0 + w1 + 1 + w2 + 1 + w3 + 1, area.y, w4, 1);

    let status_dot = match &app.engine_state {
        EngineState::Unconfigured => {
            Span::styled("○ SETUP ", Style::default().fg(WARN).add_modifier(Modifier::BOLD))
        }
        EngineState::Loading => {
            Span::styled("● LOADING ", Style::default().fg(WARN).add_modifier(Modifier::BOLD))
        }
        EngineState::Error(_) => {
            Span::styled("● ERROR ", Style::default().fg(ERR).add_modifier(Modifier::BOLD))
        }
        EngineState::Ready if app.active_job.is_some() => {
            Span::styled("● RUNNING ", Style::default().fg(MINT).add_modifier(Modifier::BOLD))
        }
        EngineState::Ready => Span::styled("● READY ", Style::default().fg(MINT)),
    };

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
        tab_span("3 Server", app.tab == Tab::Server),
        Span::raw(" "),
        tab_span("4 Settings", app.tab == Tab::Settings),
        Span::styled(" │ ", Style::default().fg(BORDER)),
        status_dot,
    ];
    if app.server_running() {
        top_spans.push(Span::styled(
            format!("● :{} ", app.server_cfg.port),
            Style::default().fg(MINT).add_modifier(Modifier::BOLD),
        ));
    }
    if app.is_playing() {
        top_spans.push(Span::styled(
            "♪ PLAY ",
            Style::default().fg(MAGENTA).add_modifier(Modifier::BOLD),
        ));
    }
    top_spans.push(Span::styled(
        truncate_chars(&app.device_name, 22),
        Style::default().fg(MUTED),
    ));
    f.render_widget(
        Paragraph::new(Line::from(top_spans)).style(Style::default().bg(BG).fg(TEXT)),
        area,
    );
}

fn render_bottom_bar(f: &mut Frame, area: Rect, app: &AppState) {
    let mut keys = match app.tab {
        Tab::Overview => String::from(" [I] Synth  [A] AddRef  [D] DelRef  [P] Play  "),
        Tab::History => String::from(" [P] Play  [U] Reuse  [D] Del  [C] Clear  "),
        Tab::Server => String::from(" [T] Start/Stop  [Enter] Edit  [←→] Adj  "),
        Tab::Settings => String::from(" [Tab] Pane  [Enter] Edit  [L] Load  [F] Scan  [W] Portable  "),
    };
    if app.is_playing() {
        keys.push_str("[S] Stop  ");
    }
    keys.push_str("[1-4] Tabs  [?] Help  [Q] Quit");

    let rem = area.width.saturating_sub(keys.chars().count() as u16) as usize;
    let status = if let Some(ref e) = app.last_error {
        Span::styled(
            format!("  ERR: {}", truncate_chars(e, rem.saturating_sub(7).max(8))),
            Style::default().fg(ERR),
        )
    } else if rem > 4 {
        Span::styled(
            format!("  {}", truncate_chars(&app.status_line, rem.saturating_sub(2))),
            Style::default().fg(MUTED),
        )
    } else {
        Span::raw("")
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(keys, Style::default().fg(HEADER)),
            status,
        ]))
        .style(Style::default().bg(BG)),
        area,
    );
}

fn render_panel_01_inference(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("INFERENCE", app.active_job.is_some());
    let inner = block.inner(area);
    f.render_widget(block, area);

    let mut lines = Vec::new();
    let auto_tag = if app.auto_play { "  [AUTO-PLAY]" } else { "" };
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
        let speed = if last.stats.rtf > 0.0 {
            1.0 / last.stats.rtf
        } else {
            0.0
        };
        lines.push(Line::from(vec![
            Span::styled("STATE   ", Style::default().fg(MUTED)),
            Span::styled("IDLE", Style::default().fg(MINT)),
            Span::styled("   VOICE ", Style::default().fg(MUTED)),
            Span::styled(
                app.selected_voice_name(),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(auto_tag, Style::default().fg(MAGENTA)),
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
            Span::styled(
                format!("{:.2}s ({} f)", last.stats.audio_sec, last.stats.n_frames),
                Style::default().fg(TEXT),
            ),
            Span::styled("   TOTAL ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.0} ms", last.stats.total_ms), Style::default().fg(TEXT)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("CFG     ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{}  [{}]", app.sampling_summary(), LANGS[app.lang_idx]),
                Style::default().fg(MUTED),
            ),
        ]));
    } else {
        let (st_label, st_color) = match &app.engine_state {
            EngineState::Ready => ("READY", MINT),
            EngineState::Loading => ("LOADING", WARN),
            EngineState::Unconfigured => ("UNCONFIGURED", WARN),
            EngineState::Error(_) => ("ERROR", ERR),
        };
        lines.push(Line::from(vec![
            Span::styled("STATE   ", Style::default().fg(MUTED)),
            Span::styled(st_label, Style::default().fg(st_color).add_modifier(Modifier::BOLD)),
            Span::styled(auto_tag, Style::default().fg(MAGENTA)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("VOICE   ", Style::default().fg(MUTED)),
            Span::styled(
                app.selected_voice_name(),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(Span::styled(
            format!("LANG    {}   {}", LANGS[app.lang_idx], app.sampling_summary()),
            Style::default().fg(MUTED),
        )));
        lines.push(Line::from(Span::styled(
            if app.engine_ready() {
                "No jobs yet. Press [I] to synthesize speech."
            } else {
                "Press [4] to configure & load GGUF models."
            },
            Style::default().fg(MUTED),
        )));
    }
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_panel_02_memory(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("MEMORY & SERVER", false);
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
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .split(inner);

    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("CUDA VRAM  ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.1}%", ratio * 100.0),
                Style::default().fg(MAGENTA).add_modifier(Modifier::BOLD),
            ),
        ])),
        chunks[0],
    );
    f.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(MAGENTA).bg(Color::Rgb(35, 42, 56)))
            .ratio(ratio)
            .label(format!(
                "{} / {}",
                format_mib(used),
                format_mib(app.vram_total_bytes)
            )),
        chunks[1],
    );
    f.render_widget(
        Paragraph::new(Line::from(vec![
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
        ])),
        chunks[2],
    );

    let srv_line = if let Some(ref snap) = app.server_snapshot {
        Line::from(vec![
            Span::styled("HTTP ", Style::default().fg(MUTED)),
            Span::styled(
                format!("● {}", snap.bind_addr),
                Style::default().fg(MINT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  req={} q={}", snap.total_requests, snap.queue_depth),
                Style::default().fg(TEXT),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("HTTP ", Style::default().fg(MUTED)),
            Span::styled("○ stopped", Style::default().fg(MUTED)),
            Span::styled("  ([3] Server)", Style::default().fg(HEADER)),
        ])
    };
    f.render_widget(Paragraph::new(srv_line), chunks[3]);
}

fn render_panel_03_speed_jobs(f: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("LAST JOBS ([P] play latest)", false);
    let inner = block.inner(area);
    f.render_widget(block, area);

    if app.history.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "(no runs yet)",
                Style::default().fg(MUTED),
            ))),
            inner,
        );
        return;
    }

    let text_w = inner.width.saturating_sub(38) as usize;
    let mut job_lines = vec![Line::from(Span::styled(
        "TIME      VOICE       DUR    RTF    TEXT",
        Style::default().fg(MUTED),
    ))];
    for job in app
        .history
        .iter()
        .rev()
        .take(inner.height.saturating_sub(1) as usize)
    {
        job_lines.push(Line::from(vec![
            Span::styled(format!("{}  ", job.timestamp), Style::default().fg(MUTED)),
            Span::styled(
                format!("{:<10}  ", truncate_chars(&job.voice, 10)),
                Style::default().fg(TEXT),
            ),
            Span::styled(format!("{:>4.1}s  ", job.stats.audio_sec), Style::default().fg(TEXT)),
            Span::styled(format!("{:.3}  ", job.stats.rtf), Style::default().fg(MINT)),
            Span::styled(
                truncate_chars(&job.text, text_w.max(4)),
                Style::default().fg(MUTED),
            ),
        ]));
    }
    f.render_widget(Paragraph::new(job_lines), inner);
}

fn render_panel_04_voice_ref(f: &mut Frame, area: Rect, app: &mut AppState) {
    let title = if let Some(ref phase) = app.ref_extract_phase {
        format!("VOICE (extracting: {phase}...)")
    } else {
        "VOICE ([A] Add  [D] Del  [R] Reload)".to_string()
    };
    let block = panel_block(&title, app.tab == Tab::Overview);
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

    let preview_w = inner.width.saturating_sub(24) as usize;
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
                truncate_chars(&v.text, preview_w.max(6)),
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

    if !app.engine_ready() {
        let (msg, color) = match &app.engine_state {
            EngineState::Unconfigured => (
                "Models not configured. Press [4] Settings -> [F] Auto-Scan or [Enter] Browse -> [L] Load.",
                WARN,
            ),
            EngineState::Loading => ("Loading Talker & Codec GGUF models on CUDA device...", HEADER),
            EngineState::Error(e) => (e.as_str(), ERR),
            EngineState::Ready => unreachable!(),
        };
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(msg, Style::default().fg(color))))
                .wrap(Wrap { trim: false }),
            inner,
        );
        return;
    }

    let Some(last) = app.history.last() else {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!(
                    "Ref: {}  |  Out: {}  |  Model: {}",
                    app.ref_dir.display(),
                    app.out_dir.display(),
                    app.model_summary
                ),
                Style::default().fg(MUTED),
            ))),
            inner,
        );
        return;
    };

    let s = &last.stats;
    let total = s.total_ms.max(1.0);
    let n_f = s.n_frames.max(1) as f64;
    let lines = vec![
        Line::from(vec![
            Span::styled(
                format!("#{} {}  ", last.id, last.timestamp),
                Style::default().fg(MUTED),
            ),
            Span::styled(&last.voice, Style::default().fg(MINT).add_modifier(Modifier::BOLD)),
            Span::styled(format!("  -> {}", last.out_path.display()), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("build ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms", s.prompt_build_ms), Style::default().fg(TEXT)),
            Span::styled("   prefill ", Style::default().fg(MUTED)),
            Span::styled(format!("{:.1}ms", s.prefill_ms), Style::default().fg(TEXT)),
            Span::styled("   talker ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.1}ms ({:.2}ms/f)", s.talker_decode_ms, s.talker_decode_ms / n_f),
                Style::default().fg(MINT),
            ),
            Span::styled("   cp ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.1}ms ({:.2}ms/f)", s.code_predictor_ms, s.code_predictor_ms / n_f),
                Style::default().fg(MAGENTA),
            ),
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
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);

    render_panel_01_inference(f, top[0], app);
    render_panel_02_memory(f, top[1], app);
    render_panel_03_speed_jobs(f, mid[0], app);
    render_panel_04_voice_ref(f, mid[1], app);
    render_panel_05_stages(f, rows[2], app);
}

fn render_history(f: &mut Frame, area: Rect, app: &mut AppState) {
    let block = panel_block(
        "HISTORY (Enter/P: play, S: stop, U: reuse, D: delete, C: clear)",
        true,
    );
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
            let exists = j.out_path.is_file();
            let mut head = vec![
                Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                Span::styled(format!("#{} {}  ", j.id, j.timestamp), Style::default().fg(MUTED)),
                Span::styled(&j.voice, Style::default().fg(MINT).add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!(
                        "  [{}]  {:.2}s  RTF {:.3}  {}",
                        j.lang,
                        j.stats.audio_sec,
                        j.stats.rtf,
                        j.out_path.display()
                    ),
                    Style::default().fg(if exists { TEXT } else { MUTED }),
                ),
            ];
            if !exists {
                head.push(Span::styled(" [missing]", Style::default().fg(WARN)));
            }
            ListItem::new(vec![
                Line::from(head),
                Line::from(Span::styled(
                    format!(
                        "    {}",
                        truncate_chars(&j.text, inner.width.saturating_sub(6) as usize)
                    ),
                    Style::default().fg(MUTED),
                )),
            ])
        })
        .collect();

    f.render_widget(List::new(items), inner);
}

fn render_server(f: &mut Frame, area: Rect, app: &mut AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7),
            Constraint::Length(9),
            Constraint::Min(6),
        ])
        .split(area);

    // Panel 1: Status & control
    let status_block = panel_block("SERVER STATUS & CONTROL ([T] Start / Stop)", false);
    let st_inner = status_block.inner(rows[0]);
    f.render_widget(status_block, rows[0]);

    let running = app.server_running();
    let toggle_label = if running { " [T] Stop Server " } else { " [T] Start Server " };
    let toggle_w = toggle_label.len() as u16;
    app.hit.server_toggle = Rect::new(st_inner.x, st_inner.y, toggle_w, 1);

    let (badge, addr_text, conns, queue, tot, ok, err, auth) =
        if let Some(ref snap) = app.server_snapshot {
            (
                Span::styled(
                    if snap.busy { "● BUSY" } else { "● RUNNING" },
                    Style::default().fg(MINT).add_modifier(Modifier::BOLD),
                ),
                format!("http://{}", snap.bind_addr),
                snap.active_conns,
                snap.queue_depth,
                snap.total_requests,
                snap.ok_requests,
                snap.err_requests,
                if snap.auth_enabled { "Bearer" } else { "None" },
            )
        } else {
            (
                Span::styled("○ STOPPED", Style::default().fg(MUTED).add_modifier(Modifier::BOLD)),
                format!("http://{}:{}", app.server_cfg.host, app.server_cfg.port),
                0,
                0,
                0,
                0,
                0,
                if app.server_cfg.api_key.as_deref().is_some_and(|s| !s.is_empty()) {
                    "Bearer"
                } else {
                    "None"
                },
            )
        };

    let st_lines = vec![
        Line::from(vec![
            Span::styled(
                toggle_label,
                Style::default()
                    .fg(BG)
                    .bg(if running { WARN } else { MINT })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("   "),
            badge,
            Span::styled(format!("   {addr_text}"), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Active Conns: ", Style::default().fg(MUTED)),
            Span::styled(format!("{conns}"), Style::default().fg(TEXT)),
            Span::styled("   Queue: ", Style::default().fg(MUTED)),
            Span::styled(format!("{queue}"), Style::default().fg(TEXT)),
            Span::styled("   Auth: ", Style::default().fg(MUTED)),
            Span::styled(auth, Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Requests    : ", Style::default().fg(MUTED)),
            Span::styled(format!("{tot} total"), Style::default().fg(TEXT)),
            Span::styled(format!("  /  {ok} ok"), Style::default().fg(MINT)),
            Span::styled(format!("  /  {err} err"), Style::default().fg(if err > 0 { ERR } else { MUTED })),
        ]),
        Line::from(Span::styled(
            "Endpoints   : GET /health  |  GET /v1/models  |  GET /v1/voices  |  POST /v1/audio/speech",
            Style::default().fg(MUTED),
        )),
        Line::from(Span::styled(
            "Shares the single loaded CUDA engine with TUI (zero extra VRAM).",
            Style::default().fg(MUTED),
        )),
    ];
    f.render_widget(Paragraph::new(st_lines), st_inner);

    // Panel 2: Server config
    let cfg_block = panel_block(
        "SERVER CONFIG (↑↓/Click select, Enter edit, ←→/-+ adjust)",
        true,
    );
    let cfg_inner = cfg_block.inner(rows[1]);
    f.render_widget(cfg_block, rows[1]);
    app.hit.server_cfg_list = cfg_inner;

    let api_display = match app.server_cfg.api_key.as_deref() {
        Some(k) if !k.is_empty() => format!("•••••• ({} chars)", k.chars().count()),
        _ => "(none)".to_string(),
    };
    let dv_display = app
        .server_cfg
        .default_voice
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("(auto)")
        .to_string();

    let cfg_rows: [(&str, String, &str); SERVER_CFG_ROW_COUNT] = [
        ("Host", app.server_cfg.host.clone(), "  (Enter to edit)"),
        ("Port", format!("{}", app.server_cfg.port), "  (←→/Enter)"),
        ("Default Voice", dv_display, "  (Enter to edit)"),
        ("API Key", api_display, "  (Enter to edit)"),
        (
            "Stream Chunk Frames",
            format!("{}", app.server_cfg.stream_chunk_frames),
            "  (1-64, ←→)",
        ),
        (
            "Auto-Start Server",
            if app.auto_start_server { "On" } else { "Off" }.to_string(),
            "  (Enter/Space toggle)",
        ),
    ];

    let lines: Vec<Line> = cfg_rows
        .iter()
        .enumerate()
        .map(|(i, (label, val, hint))| {
            let sel = i == app.server_cfg_idx;
            Line::from(vec![
                Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                Span::styled(
                    format!("{label:<22} "),
                    Style::default()
                        .fg(if sel { TEXT } else { MUTED })
                        .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
                ),
                Span::styled(
                    val.clone(),
                    Style::default()
                        .fg(if sel { MINT } else { TEXT })
                        .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
                ),
                Span::styled(*hint, Style::default().fg(MUTED)),
            ])
        })
        .collect();
    f.render_widget(Paragraph::new(lines), cfg_inner);

    // Panel 3: Recent HTTP requests
    let log_block = panel_block("RECENT HTTP REQUESTS", false);
    let log_inner = log_block.inner(rows[2]);
    f.render_widget(log_block, rows[2]);

    if app.server_logs.is_empty() {
        f.render_widget(
            Paragraph::new(Span::styled(
                "(no HTTP requests recorded yet)",
                Style::default().fg(MUTED),
            )),
            log_inner,
        );
        return;
    }

    let detail_w = log_inner.width.saturating_sub(42) as usize;
    let mut log_lines = vec![Line::from(Span::styled(
        "TIME      METHOD  PATH                  CODE  DETAIL",
        Style::default().fg(MUTED),
    ))];
    for entry in app
        .server_logs
        .iter()
        .rev()
        .take(log_inner.height.saturating_sub(1) as usize)
    {
        let code_color = if entry.status < 300 {
            MINT
        } else if entry.status < 500 {
            WARN
        } else {
            ERR
        };
        log_lines.push(Line::from(vec![
            Span::styled(format!("{}  ", entry.timestamp), Style::default().fg(MUTED)),
            Span::styled(format!("{:<6}  ", entry.method), Style::default().fg(HEADER)),
            Span::styled(
                format!("{:<20}  ", truncate_chars(&entry.path, 20)),
                Style::default().fg(TEXT),
            ),
            Span::styled(format!("{:>3}   ", entry.status), Style::default().fg(code_color)),
            Span::styled(
                truncate_chars(&entry.detail, detail_w.max(8)),
                Style::default().fg(MUTED),
            ),
        ]));
    }
    f.render_widget(Paragraph::new(log_lines), log_inner);
}

fn render_settings(f: &mut Frame, area: Rect, app: &mut AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(7), Constraint::Min(12)])
        .split(area);

    // Top hardware + config info
    let info_block = panel_block("ENGINE & HARDWARE", false);
    let info_inner = info_block.inner(rows[0]);
    f.render_widget(info_block, rows[0]);

    let used = app.vram_total_bytes.saturating_sub(app.vram_free_bytes);
    let (state_text, state_color) = match &app.engine_state {
        EngineState::Unconfigured => ("UNCONFIGURED", WARN),
        EngineState::Loading => ("LOADING", WARN),
        EngineState::Ready => ("READY", MINT),
        EngineState::Error(_) => ("ERROR", ERR),
    };
    let info_lines = vec![
        Line::from(vec![
            Span::styled("Engine State: ", Style::default().fg(MUTED)),
            Span::styled(state_text, Style::default().fg(state_color).add_modifier(Modifier::BOLD)),
            Span::styled("   GPU: ", Style::default().fg(MUTED)),
            Span::styled(&app.device_name, Style::default().fg(MINT)),
        ]),
        Line::from(vec![
            Span::styled("VRAM        : ", Style::default().fg(MUTED)),
            Span::styled(
                format!(
                    "{} used / {} total ({} free)",
                    format_mib(used),
                    format_mib(app.vram_total_bytes),
                    format_mib(app.vram_free_bytes)
                ),
                Style::default().fg(MAGENTA),
            ),
            Span::styled("   RSS: ", Style::default().fg(MUTED)),
            Span::styled(
                if app.host_rss_bytes > 0 {
                    format_mib(app.host_rss_bytes)
                } else {
                    "N/A".to_string()
                },
                Style::default().fg(TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled("Models      : ", Style::default().fg(MUTED)),
            Span::styled(&app.model_summary, Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Config File : ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{} ", app.config_loc.path.display()),
                Style::default().fg(TEXT),
            ),
            Span::styled(
                format!("[{}]", app.config_loc.label()),
                Style::default().fg(HEADER).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("History File: ", Style::default().fg(MUTED)),
            Span::styled(app.history_path.display().to_string(), Style::default().fg(MUTED)),
        ]),
    ];
    f.render_widget(Paragraph::new(info_lines), info_inner);

    // Bottom split: Left = PATHS & ENGINE, Right = SAMPLING & PREFERENCES
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(rows[1]);

    // Left panel
    app.hit.path_panel = cols[0];
    let p_block = panel_block(
        "PATHS & ENGINE ([L] Load  [F] Scan  [W] Portable)",
        app.settings_focus == SettingsFocus::Paths,
    );
    let p_inner = p_block.inner(cols[0]);
    f.render_widget(p_block, cols[0]);
    app.hit.path_list = p_inner;

    let max_val_w = p_inner.width.saturating_sub(18) as usize;
    let model_disp = app
        .model_path
        .as_deref()
        .map(|p| short_path_display(p, max_val_w.max(12)))
        .unwrap_or_else(|| "(not set)".to_string());
    let codec_disp = app
        .codec_path
        .as_deref()
        .map(|p| short_path_display(p, max_val_w.max(12)))
        .unwrap_or_else(|| "(not set)".to_string());
    let model_ok = app.model_path.as_ref().is_some_and(|p| p.is_file());
    let codec_ok = app.codec_path.as_ref().is_some_and(|p| p.is_file());

    let p_rows: [(&str, String, Color); PATH_ROW_COUNT] = [
        ("Talker GGUF", model_disp, if model_ok { MINT } else { WARN }),
        ("Codec GGUF", codec_disp, if codec_ok { MINT } else { WARN }),
        ("Ref Dir", short_path_display(&app.ref_dir, max_val_w.max(12)), TEXT),
        ("Out Dir", short_path_display(&app.out_dir, max_val_w.max(12)), TEXT),
        ("CUDA Device", format!("{}", app.device_id), TEXT),
        ("Max Seq Len", format!("{}", app.max_seq_len), TEXT),
    ];

    let mut p_lines: Vec<Line> = p_rows
        .iter()
        .enumerate()
        .map(|(i, (label, val, color))| {
            let sel = app.settings_focus == SettingsFocus::Paths && i == app.path_idx;
            Line::from(vec![
                Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                Span::styled(
                    format!("{label:<13} "),
                    Style::default()
                        .fg(if sel { TEXT } else { MUTED })
                        .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
                ),
                Span::styled(
                    val.clone(),
                    Style::default()
                        .fg(if sel { MINT } else { *color })
                        .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
                ),
            ])
        })
        .collect();
    if p_inner.height >= (PATH_ROW_COUNT as u16) + 3 {
        p_lines.push(Line::from(Span::raw("")));
        p_lines.push(Line::from(Span::styled(
            "Enter: browse GGUF / edit dir",
            Style::default().fg(MUTED),
        )));
        p_lines.push(Line::from(Span::styled(
            "←→: adjust CUDA Device / Max Seq Len",
            Style::default().fg(MUTED),
        )));
    }
    f.render_widget(Paragraph::new(p_lines), p_inner);

    // Right panel
    app.hit.cfg_panel = cols[1];
    let c_block = panel_block(
        "SAMPLING & PREFERENCES ([X] Reset Defaults)",
        app.settings_focus == SettingsFocus::Sampling,
    );
    let c_inner = c_block.inner(cols[1]);
    f.render_widget(c_block, cols[1]);
    app.hit.cfg_list = c_inner;

    let s = &app.sampling;
    let greedy_hint = if !s.do_sample { " (unused)" } else { "" };
    let rows_data: [(&str, String, &str, bool); CFG_ROW_COUNT] = [
        (
            "Mode",
            if s.do_sample { "Sample" } else { "Greedy" }.to_string(),
            " (toggle)",
            false,
        ),
        ("Temperature", format!("{:.2}", s.temperature), greedy_hint, !s.do_sample),
        ("Top-K", format!("{}", s.top_k), greedy_hint, !s.do_sample),
        ("Top-P", format!("{:.2}", s.top_p), greedy_hint, !s.do_sample),
        ("Rep Penalty", format!("{:.2}", s.repetition_penalty), " (1.0-2.0)", false),
        (
            "Max Frames",
            format!("{} (~{:.0}s)", s.max_new_tokens, s.max_new_tokens as f64 / 12.5),
            "",
            false,
        ),
        (
            "Seed Mode",
            if app.random_seed { "Random" } else { "Fixed" }.to_string(),
            " (toggle)",
            false,
        ),
        (
            "Seed Value",
            format!("{}", s.seed),
            if app.random_seed { " (rand)" } else { " (Enter)" },
            app.random_seed,
        ),
        (
            "Auto-Play",
            if app.auto_play { "On" } else { "Off" }.to_string(),
            " (toggle)",
            false,
        ),
    ];

    // Fixed column alignment so mouse hitboxes match:
    // [0..2] "▸ " | [2..15] label(13) | [15] " " | [16..19] "[-]" | [19..35] " value(14) " | [35..38] "[+]"
    let cfg_lines: Vec<Line> = rows_data
        .iter()
        .enumerate()
        .map(|(i, (label, val, hint, dimmed))| {
            let sel = app.settings_focus == SettingsFocus::Sampling && i == app.cfg_idx;
            let val_color = if *dimmed {
                MUTED
            } else if sel {
                MINT
            } else {
                TEXT
            };
            let btn_color = if sel { HEADER } else { MUTED };
            Line::from(vec![
                Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                Span::styled(
                    format!("{label:<13} "),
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
            ])
        })
        .collect();
    f.render_widget(Paragraph::new(cfg_lines), c_inner);
}

fn centered_rect(percent_x: u16, height: u16, r: Rect) -> Rect {
    let clamped_h = height.min(r.height);
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(0),
            Constraint::Length(clamped_h),
            Constraint::Min(0),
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
    let popup = centered_rect(82, 10, f.area());
    f.render_widget(Clear, popup);
    let auto_tag = if app.auto_play { "ON" } else { "OFF" };
    let seed_tag = if app.random_seed { "RAND" } else { "FIX" };
    let title = format!(
        " SYNTHESIZE | Voice: {} | Lang: {} (Tab) | {} | AutoPlay:{auto_tag} | Seed:{seed_tag} ",
        app.selected_voice_name(),
        LANGS[app.lang_idx],
        app.sampling_summary()
    );
    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(MINT).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MINT))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);

    let lines = vec![
        Line::from(Span::styled(
            "Tab lang  Ctrl+R rand seed  Ctrl+P auto-play  ↑ recall  Ctrl+U clear  Enter run  Esc hide",
            Style::default().fg(MUTED),
        )),
        Line::from(Span::raw("")),
        Line::from(render_text_input_spans(&app.input, true)),
    ];
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_add_ref_modal(f: &mut Frame, m: &AddRefModal) {
    let popup = centered_rect(80, 13, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " ADD REFERENCE VOICE (WAV -> .spk/.rvq/.txt) ",
            Style::default().fg(MINT).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MINT))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);

    let mut lines = vec![
        Line::from(Span::styled(
            "Tab/↑↓ switch field  Ctrl+O browse WAV  Enter extract  Esc cancel",
            Style::default().fg(MUTED),
        )),
        Line::from(Span::raw("")),
    ];

    let fields = [
        ("Preset Name :", &m.name, 0usize),
        ("WAV Path    :", &m.wav_path, 1usize),
        ("Transcript  :", &m.transcript, 2usize),
    ];
    for (label, inp, idx) in fields {
        let active = m.focus == idx;
        let mut row = vec![
            Span::styled(if active { "▸ " } else { "  " }, Style::default().fg(MINT)),
            Span::styled(
                format!("{label} "),
                Style::default()
                    .fg(if active { HEADER } else { MUTED })
                    .add_modifier(if active { Modifier::BOLD } else { Modifier::empty() }),
            ),
        ];
        row.extend(render_text_input_spans(inp, active));
        lines.push(Line::from(row));
        lines.push(Line::from(Span::raw("")));
    }

    if let Some(ref err) = m.error {
        lines.push(Line::from(Span::styled(
            format!("ERR: {err}"),
            Style::default().fg(ERR),
        )));
    }
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_file_picker_modal(f: &mut Frame, app: &mut AppState, m: &mut FilePickerModal) {
    let popup = centered_rect(84, 22, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" {} ", m.title()),
            Style::default().fg(HEADER).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER_FOCUS))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(4),
            Constraint::Length(1),
        ])
        .split(inner);

    let header_lines = if m.manual_mode {
        let mut row = vec![Span::styled("Path: ", Style::default().fg(HEADER))];
        row.extend(render_text_input_spans(&m.manual_input, true));
        vec![
            Line::from(Span::styled(
                "Manual input mode | Enter confirm  Tab/Esc back to browser",
                Style::default().fg(MUTED),
            )),
            Line::from(row),
        ]
    } else {
        vec![
            Line::from(Span::styled(
                "↑↓/jk/Click select  Enter open/choose  Bksp up  E/Tab manual path  Esc cancel",
                Style::default().fg(MUTED),
            )),
            Line::from(vec![
                Span::styled("Dir: ", Style::default().fg(HEADER)),
                Span::styled(m.dir.display().to_string(), Style::default().fg(TEXT)),
            ]),
        ]
    };
    f.render_widget(Paragraph::new(header_lines), chunks[0]);

    app.hit.picker_list = chunks[1];
    let visible = (chunks[1].height as usize).max(1);
    if m.idx < m.scroll {
        m.scroll = m.idx;
    } else if m.idx >= m.scroll + visible {
        m.scroll = m.idx + 1 - visible;
    }

    let name_w = chunks[1].width.saturating_sub(28) as usize;
    let items: Vec<ListItem> = m
        .entries
        .iter()
        .enumerate()
        .skip(m.scroll)
        .map(|(i, e)| {
            let sel = i == m.idx && !m.manual_mode;
            let name_color = if sel {
                MINT
            } else if e.is_dir {
                HEADER
            } else {
                TEXT
            };
            ListItem::new(Line::from(vec![
                Span::styled(if sel { "▸ " } else { "  " }, Style::default().fg(MINT)),
                Span::styled(
                    format!("{:<w$} ", truncate_chars(&e.label, name_w.max(12)), w = name_w.max(12)),
                    Style::default()
                        .fg(name_color)
                        .add_modifier(if sel { Modifier::BOLD } else { Modifier::empty() }),
                ),
                Span::styled(&e.tag, Style::default().fg(if e.is_dir { MUTED } else { MAGENTA })),
            ]))
        })
        .collect();
    f.render_widget(List::new(items), chunks[1]);

    if let Some(ref err) = m.error {
        f.render_widget(
            Paragraph::new(Span::styled(err.as_str(), Style::default().fg(ERR))),
            chunks[2],
        );
    } else if m.entries.is_empty() {
        f.render_widget(
            Paragraph::new(Span::styled("(no matching files)", Style::default().fg(MUTED))),
            chunks[2],
        );
    }
}

fn render_edit_field_modal(f: &mut Frame, m: &EditFieldModal) {
    let popup = centered_rect(72, 7, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" {} ", m.kind.title()),
            Style::default().fg(MINT).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MINT))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);

    let mut lines = vec![
        Line::from(Span::styled(
            "Enter save  Ctrl+U clear  Esc cancel",
            Style::default().fg(MUTED),
        )),
        Line::from(Span::raw("")),
        Line::from(render_text_input_spans(&m.input, true)),
    ];
    if let Some(ref err) = m.error {
        lines.push(Line::from(Span::styled(
            format!("ERR: {err}"),
            Style::default().fg(ERR),
        )));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn render_confirm_modal(f: &mut Frame, m: &ConfirmModal) {
    let (title, body, hint) = match m {
        ConfirmModal::DeleteVoice { name } => (
            " DELETE VOICE PRESET ",
            format!("Delete '{name}' (.spk / .rvq / .txt) from disk?"),
            "[Y / Enter] Delete    [Esc / N] Cancel",
        ),
        ConfirmModal::DeleteHistory {
            file_exists, path, ..
        } => {
            if *file_exists {
                (
                    " DELETE HISTORY ITEM ",
                    format!("Remove entry for '{}'?", path.display()),
                    "[Y] Delete entry + WAV    [R] Entry only    [Esc / N] Cancel",
                )
            } else {
                (
                    " DELETE HISTORY ITEM ",
                    format!("Remove entry for '{}' (file missing)?", path.display()),
                    "[Y / Enter] Remove entry    [Esc / N] Cancel",
                )
            }
        }
        ConfirmModal::ClearHistory => (
            " CLEAR HISTORY ",
            "Clear all history records (WAV files on disk are kept)?".to_string(),
            "[Y / Enter] Clear all    [Esc / N] Cancel",
        ),
    };
    let popup = centered_rect(72, 7, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default().fg(WARN).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(WARN))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);
    let lines = vec![
        Line::from(Span::styled(body, Style::default().fg(TEXT))),
        Line::from(Span::raw("")),
        Line::from(Span::styled(
            hint,
            Style::default().fg(HEADER).add_modifier(Modifier::BOLD),
        )),
    ];
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_help_modal(f: &mut Frame, app: &AppState) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    match app.tab {
        Tab::Overview => {
            lines.push(Line::from("  ↑↓ / j/k / Click   Select voice preset"));
            lines.push(Line::from("  Enter              Confirm & save active voice"));
            lines.push(Line::from("  A                  Add new reference voice (WAV -> preset)"));
            lines.push(Line::from("  D                  Delete selected reference voice"));
            lines.push(Line::from("  P                  Play latest generated WAV"));
        }
        Tab::History => {
            lines.push(Line::from("  ↑↓ / j/k / Click   Select history item"));
            lines.push(Line::from("  Enter / P          Play selected WAV (stops previous)"));
            lines.push(Line::from("  U                  Reuse text/voice/lang in input modal"));
            lines.push(Line::from("  D / Delete         Delete history entry (and optional WAV)"));
            lines.push(Line::from("  C                  Clear all history records"));
        }
        Tab::Server => {
            lines.push(Line::from("  T                  Start / Stop embedded HTTP server"));
            lines.push(Line::from("  ↑↓ / j/k / Click   Select server config row"));
            lines.push(Line::from("  Enter / Space      Edit field or toggle Auto-Start"));
            lines.push(Line::from("  ←→ / h/l / -+      Adjust Port / Chunk Frames / Auto-Start"));
        }
        Tab::Settings => {
            lines.push(Line::from("  Tab / Click        Switch pane: Paths <-> Sampling"));
            lines.push(Line::from("  ↑↓ / j/k / Click   Select setting row"));
            lines.push(Line::from("  Enter              Browse GGUF / Edit dir / Seed / Toggle"));
            lines.push(Line::from("  ←→ / h/l / -+      Adjust value (Shift+←→: ±100 on Seed)"));
            lines.push(Line::from("  L                  Load / Hot-reload CUDA engine"));
            lines.push(Line::from("  F                  Auto-scan directories for GGUF models"));
            lines.push(Line::from("  W                  Save portable ./qwentts-rs.toml"));
            lines.push(Line::from("  X                  Reset sampling config to model defaults"));
        }
    }
    if app.is_playing() {
        lines.push(Line::from("  S / Space          Stop audio playback"));
    }
    lines.push(Line::from("  I                  Open synthesis input modal"));
    lines.push(Line::from("  R                  Rescan ref_dir for voice presets"));
    lines.push(Line::from("  1 / 2 / 3 / 4      Switch tabs: Overview/History/Server/Settings"));
    lines.push(Line::from("  ? / Esc            Toggle or close help overlay"));
    lines.push(Line::from("  Q / Ctrl+C         Quit (auto-saves pending config)"));

    let height = ((lines.len() as u16) + 2).min(f.area().height);
    let popup = centered_rect(76, height, f.area());
    f.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " KEYBINDINGS ",
            Style::default().fg(HEADER).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER_FOCUS))
        .style(Style::default().bg(PANEL_BG).fg(TEXT));
    let inner = block.inner(popup);
    f.render_widget(block, popup);
    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn draw_ui(f: &mut Frame, app: &mut AppState) {
    app.hit = Default::default();
    f.render_widget(Block::default().style(Style::default().bg(BG)), f.area());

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
        Tab::Server => render_server(f, root[1], app),
        Tab::Settings => render_settings(f, root[1], app),
    }
    render_bottom_bar(f, root[2], app);

    // Render active modal (take temporarily only for FilePicker which stores hit area).
    match std::mem::replace(&mut app.modal, ActiveModal::None) {
        ActiveModal::None => {}
        ActiveModal::SynthInput => {
            render_input_modal(f, app);
            app.modal = ActiveModal::SynthInput;
        }
        ActiveModal::AddRef(m) => {
            render_add_ref_modal(f, &m);
            app.modal = ActiveModal::AddRef(m);
        }
        ActiveModal::FilePicker(mut m) => {
            render_file_picker_modal(f, app, &mut m);
            app.modal = ActiveModal::FilePicker(m);
        }
        ActiveModal::EditField(m) => {
            render_edit_field_modal(f, &m);
            app.modal = ActiveModal::EditField(m);
        }
        ActiveModal::Confirm(m) => {
            render_confirm_modal(f, &m);
            app.modal = ActiveModal::Confirm(m);
        }
        ActiveModal::Help => {
            render_help_modal(f, app);
            app.modal = ActiveModal::Help;
        }
    }
}
