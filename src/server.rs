//! OpenAI-compatible HTTP TTS server (`qwentts-rs serve`).
//!
//! Uses a lean HTTP/1.1 transport (`std::net::TcpListener` + `httparse` + `serde_json`)
//! backed by a dedicated single-thread CUDA worker for thread-affinity safety on
//! Linux and Windows.
//!
//! Endpoints:
//! - `GET  /health` (and `GET /`, `HEAD /health`)
//! - `GET  /v1/models`
//! - `GET  /v1/models/:id`
//! - `GET  /v1/voices` (and alias `GET /v1/audio/voices`)
//! - `POST /v1/audio/speech` (non-streaming `wav`/`pcm` and chunked streaming)

use crate::config::AppConfig;
use crate::model::codec_decoder::TOKENIZER_SAMPLE_RATE;
use crate::pipeline::{
    EngineConfig, PerfStats, SamplingParams, SynthesizeRequest, TtsEngine, VoiceCloneRef,
};
use crate::ref_store::{
    load_voice_clone_ref, scan_ref_dir, validate_voice_name, DEFAULT_REF_DIR,
};
use crate::wav::{encode_wav_pcm16, pcm16_le_bytes, wav_pcm16_streaming_header};
use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use time::{OffsetDateTime, UtcOffset};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const MODEL_ALIASES: [&str; 3] = ["qwen3-tts", "tts-1", "tts-1-hd"];
const OPENAI_VOICE_ALIASES: [&str; 13] = [
    "alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer",
    "verse", "marin", "cedar",
];

const CORS_HEADERS: &str = "\
Access-Control-Allow-Origin: *\r\n\
Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
Access-Control-Allow-Headers: Authorization, Content-Type, X-Requested-With\r\n\
Access-Control-Expose-Headers: X-Audio-Duration, X-Gen-Time-Ms, X-RTF, X-Frames, X-Sample-Rate, X-TTFA-Ms\r\n";

/// CLI arguments for `qwentts-rs serve` (omitted fields fall back to config file defaults).
#[derive(Debug, Clone, Default, Args)]
pub struct ServerArgs {
    /// Path to talker GGUF model
    #[arg(short, long)]
    pub model: Option<PathBuf>,

    /// Path to 12 Hz codec GGUF model
    #[arg(short, long)]
    pub codec: Option<PathBuf>,

    /// Bind host address
    #[arg(long)]
    pub host: Option<String>,

    /// Bind TCP port
    #[arg(long)]
    pub port: Option<u16>,

    /// Directory containing voice presets (.spk / .rvq / .txt)
    #[arg(long, alias = "voices-dir")]
    pub ref_dir: Option<PathBuf>,

    /// Default voice preset or built-in speaker when voice is omitted or set to an OpenAI alias
    #[arg(long)]
    pub default_voice: Option<String>,

    /// Optional Bearer API key for /v1/* endpoints (falls back to QWENTTS_API_KEY env var)
    #[arg(long)]
    pub api_key: Option<String>,

    /// CUDA device index
    #[arg(long)]
    pub device: Option<usize>,

    /// Maximum Talker KV-cache sequence length
    #[arg(long)]
    pub max_seq_len: Option<usize>,

    /// Default frames per audio chunk when streaming (1..=64)
    #[arg(long)]
    pub stream_chunk_frames: Option<usize>,
}

impl ServerArgs {
    pub fn resolve(self, cfg: &AppConfig) -> Result<ServerConfig> {
        let model = self
            .model
            .or_else(|| cfg.paths.model.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "talker model path not specified (pass -m/--model or configure paths.model in qwentts-rs)"
                )
            })?;
        let codec = self
            .codec
            .or_else(|| cfg.paths.codec.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "codec model path not specified (pass -c/--codec or configure paths.codec in qwentts-rs)"
                )
            })?;
        let host = self
            .host
            .unwrap_or_else(|| cfg.server.host.clone());
        let port = self.port.unwrap_or(cfg.server.port);
        let ref_dir = self
            .ref_dir
            .unwrap_or_else(|| cfg.paths.ref_dir.clone());
        let default_voice = self
            .default_voice
            .or_else(|| cfg.server.default_voice.clone())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let api_key = self
            .api_key
            .or_else(|| cfg.server.api_key.clone())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let device = self.device.unwrap_or(cfg.device.index);
        let max_seq_len = self.max_seq_len.unwrap_or(cfg.device.max_seq_len);
        let stream_chunk_frames = self
            .stream_chunk_frames
            .unwrap_or(cfg.server.stream_chunk_frames)
            .clamp(1, 64);

        if port == 0 {
            bail!("--port must be between 1 and 65535");
        }

        Ok(ServerConfig {
            model,
            codec,
            host,
            port,
            ref_dir,
            default_voice,
            api_key,
            device,
            max_seq_len,
            stream_chunk_frames,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Path to talker GGUF model
    pub model: PathBuf,

    /// Path to 12 Hz codec GGUF model
    pub codec: PathBuf,

    /// Bind host address
    pub host: String,

    /// Bind TCP port
    pub port: u16,

    /// Directory containing voice presets (.spk / .rvq / .txt)
    pub ref_dir: PathBuf,

    /// Default voice preset or built-in speaker when voice is omitted or set to an OpenAI alias
    pub default_voice: Option<String>,

    /// Optional Bearer API key for /v1/* endpoints (falls back to QWENTTS_API_KEY env var)
    pub api_key: Option<String>,

    /// CUDA device index
    pub device: usize,

    /// Maximum Talker KV-cache sequence length
    pub max_seq_len: usize,

    /// Default frames per audio chunk when streaming (1..=64)
    pub stream_chunk_frames: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            codec: PathBuf::new(),
            host: "0.0.0.0".to_string(),
            port: 8080,
            ref_dir: PathBuf::from(DEFAULT_REF_DIR),
            default_voice: None,
            api_key: None,
            device: 0,
            max_seq_len: 4096,
            stream_chunk_frames: 8,
        }
    }
}

/// Options for launching the embedded HTTP server inside the TUI.
#[derive(Debug, Clone)]
pub struct EmbeddedServerOptions {
    pub host: String,
    pub port: u16,
    pub ref_dir: PathBuf,
    pub default_voice: Option<String>,
    pub api_key: Option<String>,
    pub stream_chunk_frames: usize,
}

/// Live request log entry pushed to the TUI.
#[derive(Debug, Clone)]
pub struct ServerRequestLog {
    pub timestamp: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub detail: String,
}

/// Snapshot of embedded HTTP server status and counters.
#[derive(Debug, Clone)]
pub struct ServerStatusSnapshot {
    pub bind_addr: String,
    pub active_conns: usize,
    pub queue_depth: usize,
    pub total_requests: u64,
    pub ok_requests: u64,
    pub err_requests: u64,
    pub busy: bool,
    pub auth_enabled: bool,
    pub stream_chunk_frames: usize,
}

fn srv_local_hms() -> String {
    static OFFSET: OnceLock<UtcOffset> = OnceLock::new();
    let off = *OFFSET.get_or_init(|| UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC));
    let dt = OffsetDateTime::now_utc().to_offset(off);
    format!("{:02}:{:02}:{:02}", dt.hour(), dt.minute(), dt.second())
}

/// OpenAI-compatible `POST /v1/audio/speech` request DTO.
#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: Option<String>,
    pub speed: Option<f32>,
    #[serde(default, alias = "instruct")]
    pub instructions: Option<String>,
    #[serde(default, alias = "lang")]
    pub language: Option<String>,
    pub stream: Option<bool>,
    pub stream_format: Option<String>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    #[serde(default, alias = "rep_pen")]
    pub repetition_penalty: Option<f32>,
    #[serde(default, alias = "max_new_tokens", alias = "max_frames")]
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub do_sample: Option<bool>,
    pub greedy: Option<bool>,
    pub chunk_frames: Option<usize>,
}

/// Voice preset entry returned by `GET /v1/voices`.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub has_spk: bool,
    pub has_rvq: bool,
    pub has_ref_text: bool,
    pub frames: usize,
    pub duration_sec: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct BuiltinSpeakerMeta {
    pub name: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ServerMeta {
    pub model_id: String,
    pub model_size: String,
    pub model_type: String,
    pub device_name: String,
    pub sample_rate: u32,
    pub created_unix: u64,
    pub default_sampling: SamplingParams,
    pub builtin_speakers: Vec<BuiltinSpeakerMeta>,
}

impl ServerMeta {
    pub(crate) fn from_engine(engine: &TtsEngine, model_path: &Path) -> Self {
        let model_id = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("qwen3-tts")
            .to_string();
        let device_name = engine
            .device_name()
            .unwrap_or_else(|_| "unknown".to_string());
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let builtin_speakers = engine
            .talker
            .speakers
            .iter()
            .map(|s| BuiltinSpeakerMeta {
                name: s.name.clone(),
            })
            .collect();

        Self {
            model_id,
            model_size: engine.talker.model_size.clone(),
            model_type: engine.talker.model_type.clone(),
            device_name,
            sample_rate: TOKENIZER_SAMPLE_RATE,
            created_unix,
            default_sampling: engine.default_sampling(),
            builtin_speakers,
        }
    }
}

pub(crate) struct FullResponse {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub stats: PerfStats,
}

pub(crate) enum StreamMessage {
    Chunk(Vec<f32>),
    Done,
    Error(String),
}

pub(crate) enum WorkerJob {
    Full {
        req: SynthesizeRequest,
        resp_tx: mpsc::Sender<Result<FullResponse, String>>,
    },
    Stream {
        req: SynthesizeRequest,
        chunk_frames: usize,
        event_tx: mpsc::Sender<StreamMessage>,
    },
}

impl WorkerJob {
    pub(crate) fn fail(self, msg: impl Into<String>) {
        let msg = msg.into();
        match self {
            Self::Full { resp_tx, .. } => {
                let _ = resp_tx.send(Err(msg));
            }
            Self::Stream { event_tx, .. } => {
                let _ = event_tx.send(StreamMessage::Error(msg));
            }
        }
    }
}

pub(crate) fn execute_worker_job(engine: &mut TtsEngine, job: WorkerJob) {
    match job {
        WorkerJob::Full { req, resp_tx } => {
            let res = engine.synthesize(&req, None).map(|r| FullResponse {
                samples: r.samples,
                sample_rate: r.sample_rate,
                stats: r.stats,
            });
            let _ = resp_tx.send(res.map_err(|e| format!("{e:#}")));
        }
        WorkerJob::Stream {
            req,
            chunk_frames,
            event_tx,
        } => {
            let res = engine.synthesize_stream(&req, chunk_frames, |pcm| {
                Ok(event_tx.send(StreamMessage::Chunk(pcm.to_vec())).is_ok())
            });
            match res {
                Ok(_stats) => {
                    let _ = event_tx.send(StreamMessage::Done);
                }
                Err(err) => {
                    let _ = event_tx.send(StreamMessage::Error(format!("{err:#}")));
                }
            }
        }
    }
}

enum JobDispatcher {
    Channel(mpsc::Sender<WorkerJob>),
    Callback(Arc<dyn Fn(WorkerJob) -> bool + Send + Sync>),
}

impl JobDispatcher {
    fn send(&self, job: WorkerJob) -> bool {
        match self {
            Self::Channel(tx) => tx.send(job).is_ok(),
            Self::Callback(cb) => cb(job),
        }
    }
}

struct ServerState {
    meta: ServerMeta,
    ref_dir: PathBuf,
    default_voice: Option<String>,
    api_key: Option<String>,
    default_stream_chunk_frames: usize,
    dispatcher: JobDispatcher,
    quiet: bool,
    log_tx: Option<mpsc::Sender<ServerRequestLog>>,
    busy: AtomicBool,
    queue_depth: AtomicUsize,
    active_conns: AtomicUsize,
    total_requests: AtomicU64,
    ok_requests: AtomicU64,
    err_requests: AtomicU64,
}

impl ServerState {
    fn record_log(&self, method: &str, path: &str, status: u16, detail: impl Into<String>) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        if status < 400 {
            self.ok_requests.fetch_add(1, Ordering::Relaxed);
        } else {
            self.err_requests.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(ref tx) = self.log_tx {
            let _ = tx.send(ServerRequestLog {
                timestamp: srv_local_hms(),
                method: method.to_string(),
                path: path.to_string(),
                status,
                detail: detail.into(),
            });
        }
    }
}

/// Handle to an embedded HTTP server running alongside the TUI.
/// Dropping the handle stops the listener immediately and frees the TCP port.
pub struct EmbeddedServerHandle {
    bind_addr: String,
    state: Arc<ServerState>,
    worker_busy: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    accept_handle: Option<thread::JoinHandle<()>>,
}

impl EmbeddedServerHandle {
    pub(crate) fn start(
        opts: EmbeddedServerOptions,
        meta: ServerMeta,
        dispatch: Arc<dyn Fn(WorkerJob) -> bool + Send + Sync>,
        worker_busy: Arc<AtomicBool>,
        log_tx: mpsc::Sender<ServerRequestLog>,
    ) -> Result<Self> {
        let api_key = opts
            .api_key
            .or_else(|| std::env::var("QWENTTS_API_KEY").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let bind_addr = format!("{}:{}", opts.host, opts.port);
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("failed to bind HTTP server on {bind_addr}"))?;
        let actual_addr = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or(bind_addr);

        let state = Arc::new(ServerState {
            meta,
            ref_dir: opts.ref_dir,
            default_voice: opts.default_voice,
            api_key,
            default_stream_chunk_frames: opts.stream_chunk_frames.clamp(1, 64),
            dispatcher: JobDispatcher::Callback(dispatch),
            quiet: true,
            log_tx: Some(log_tx),
            busy: AtomicBool::new(false),
            queue_depth: AtomicUsize::new(0),
            active_conns: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            ok_requests: AtomicU64::new(0),
            err_requests: AtomicU64::new(0),
        });

        let shutdown = Arc::new(AtomicBool::new(false));
        let state_bg = Arc::clone(&state);
        let busy_bg = Arc::clone(&worker_busy);
        let shutdown_bg = Arc::clone(&shutdown);
        let accept_handle = thread::Builder::new()
            .name("embedded-http".to_string())
            .spawn(move || {
                let _ = serve_listener_with_busy(listener, state_bg, busy_bg, shutdown_bg);
            })
            .context("failed to spawn embedded HTTP server thread")?;

        Ok(Self {
            bind_addr: actual_addr,
            state,
            worker_busy,
            shutdown,
            accept_handle: Some(accept_handle),
        })
    }

    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    pub fn snapshot(&self) -> ServerStatusSnapshot {
        ServerStatusSnapshot {
            bind_addr: self.bind_addr.clone(),
            active_conns: self.state.active_conns.load(Ordering::Relaxed),
            queue_depth: self.state.queue_depth.load(Ordering::Relaxed),
            total_requests: self.state.total_requests.load(Ordering::Relaxed),
            ok_requests: self.state.ok_requests.load(Ordering::Relaxed),
            err_requests: self.state.err_requests.load(Ordering::Relaxed),
            busy: self.worker_busy.load(Ordering::Acquire)
                || self.state.busy.load(Ordering::Acquire),
            auth_enabled: self.state.api_key.is_some(),
            stream_chunk_frames: self.state.default_stream_chunk_frames,
        }
    }

    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.accept_handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for EmbeddedServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct ActiveConnGuard {
    state: Arc<ServerState>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.state.active_conns.fetch_sub(1, Ordering::Relaxed);
    }
}

struct QueueGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> QueueGuard<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    keep_alive: bool,
}

impl ParsedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioFormat {
    Wav,
    Pcm,
}

impl AudioFormat {
    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

struct ApiError {
    status: u16,
    reason: &'static str,
    message: String,
    err_type: &'static str,
    param: Option<&'static str>,
    code: Option<&'static str>,
    allow: Option<&'static str>,
}

impl ApiError {
    fn bad_request(message: impl Into<String>, param: Option<&'static str>) -> Self {
        Self {
            status: 400,
            reason: "Bad Request",
            message: message.into(),
            err_type: "invalid_request_error",
            param,
            code: None,
            allow: None,
        }
    }

    fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: 401,
            reason: "Unauthorized",
            message: message.into(),
            err_type: "authentication_error",
            param: None,
            code: Some("invalid_api_key"),
            allow: None,
        }
    }

    fn not_found(message: impl Into<String>, code: Option<&'static str>) -> Self {
        Self {
            status: 404,
            reason: "Not Found",
            message: message.into(),
            err_type: "not_found_error",
            param: None,
            code,
            allow: None,
        }
    }

    fn method_not_allowed(allow: &'static str) -> Self {
        Self {
            status: 405,
            reason: "Method Not Allowed",
            message: format!("Method not allowed. Allowed: {allow}"),
            err_type: "invalid_request_error",
            param: None,
            code: Some("method_not_allowed"),
            allow: Some(allow),
        }
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: 413,
            reason: "Payload Too Large",
            message: message.into(),
            err_type: "invalid_request_error",
            param: None,
            code: Some("payload_too_large"),
            allow: None,
        }
    }

    fn server_error(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            reason: "Internal Server Error",
            message: message.into(),
            err_type: "server_error",
            param: None,
            code: None,
            allow: None,
        }
    }
}

pub fn run_server(cfg: ServerConfig) -> Result<()> {
    let api_key = cfg
        .api_key
        .clone()
        .or_else(|| std::env::var("QWENTTS_API_KEY").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let default_stream_chunk_frames = cfg.stream_chunk_frames.clamp(1, 64);
    let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
    let (init_tx, init_rx) = mpsc::channel::<Result<ServerMeta>>();
    let busy = Arc::new(AtomicBool::new(false));
    let busy_worker = Arc::clone(&busy);

    let model_path = cfg.model.clone();
    let engine_cfg = EngineConfig {
        talker_model: cfg.model.clone(),
        codec_model: cfg.codec.clone(),
        device_id: cfg.device,
        max_seq_len: cfg.max_seq_len,
        quiet: true,
    };

    eprintln!(
        "[Server] Loading engine (model={}, codec={}, device={}) ...",
        cfg.model.display(),
        cfg.codec.display(),
        cfg.device
    );

    let worker_handle = thread::Builder::new()
        .name("engine-worker".to_string())
        .spawn(move || {
            let mut engine = match TtsEngine::load(engine_cfg) {
                Ok(e) => e,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            };

            let meta = ServerMeta::from_engine(&engine, &model_path);
            if init_tx.send(Ok(meta)).is_err() {
                return;
            }

            while let Ok(job) = job_rx.recv() {
                busy_worker.store(true, Ordering::Release);
                execute_worker_job(&mut engine, job);
                busy_worker.store(false, Ordering::Release);
            }
        })
        .context("failed to spawn engine-worker thread")?;

    let meta = init_rx
        .recv()
        .context("engine-worker exited before finishing initialization")??;

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("failed to bind HTTP server on {bind_addr}"))?;

    let ref_count = scan_ref_dir(&cfg.ref_dir).map(|v| v.len()).unwrap_or(0);
    eprintln!(
        "[Server] Ready on http://{bind_addr} | model={} ({} {}) | device={} | refs={} | builtins={} | auth={} | stream_chunk_frames={}",
        meta.model_id,
        meta.model_size,
        meta.model_type,
        meta.device_name,
        ref_count,
        meta.builtin_speakers.len(),
        if api_key.is_some() { "bearer" } else { "none" },
        default_stream_chunk_frames
    );

    let state = Arc::new(ServerState {
        meta,
        ref_dir: cfg.ref_dir,
        default_voice: cfg.default_voice,
        api_key,
        default_stream_chunk_frames,
        dispatcher: JobDispatcher::Channel(job_tx),
        quiet: false,
        log_tx: None,
        busy: AtomicBool::new(false),
        queue_depth: AtomicUsize::new(0),
        active_conns: AtomicUsize::new(0),
        total_requests: AtomicU64::new(0),
        ok_requests: AtomicU64::new(0),
        err_requests: AtomicU64::new(0),
    });

    let state_res =
        serve_listener_with_busy(listener, state, busy, Arc::new(AtomicBool::new(false)));
    drop(worker_handle);
    state_res
}

fn serve_listener_with_busy(
    listener: TcpListener,
    state: Arc<ServerState>,
    worker_busy: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let _ = listener.set_nonblocking(true);
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let mut stream = match listener.accept() {
            Ok((s, _)) => {
                // Crucial on Windows/macOS where accepted sockets can inherit non-blocking mode.
                let _ = s.set_nonblocking(false);
                s
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(40));
                continue;
            }
            Err(err) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                if !state.quiet {
                    eprintln!("[Server] accept error: {err}");
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
        };

        if shutdown.load(Ordering::Acquire) {
            break;
        }

        let prev = state.active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNS {
            state.active_conns.fetch_sub(1, Ordering::Release);
            let _ = write_json_error(
                &mut stream,
                &ApiError {
                    status: 503,
                    reason: "Service Unavailable",
                    message: "Server connection limit reached".to_string(),
                    err_type: "server_error",
                    param: None,
                    code: Some("server_overloaded"),
                    allow: None,
                },
                false,
            );
            continue;
        }

        let conn_state = Arc::clone(&state);
        let conn_busy = Arc::clone(&worker_busy);
        let guard = ActiveConnGuard {
            state: Arc::clone(&state),
        };
        let _ = thread::Builder::new()
            .name("http-conn".to_string())
            .spawn(move || {
                let _guard = guard;
                handle_connection(stream, &conn_state, &conn_busy);
            });
    }
    Ok(())
}

#[cfg(test)]
fn serve_listener(
    listener: TcpListener,
    state: Arc<ServerState>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let worker_busy = Arc::new(AtomicBool::new(false));
    serve_listener_with_busy(listener, state, worker_busy, shutdown)
}

fn handle_connection(mut stream: TcpStream, state: &ServerState, worker_busy: &AtomicBool) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));

    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    loop {
        match read_http_request(&mut stream, &mut buf) {
            Ok(Some(req)) => {
                let keep_alive = req.keep_alive;
                let ok = dispatch_request(&mut stream, &req, state, worker_busy);
                if !keep_alive || !ok {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                let _ = write_json_error(&mut stream, &err, false);
                break;
            }
        }
    }
}

fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Result<Option<ParsedRequest>, ApiError> {
    let mut temp = [0u8; 4096];

    let (method, path, http_minor, headers, header_end) = loop {
        if !buf.is_empty() {
            let mut hdr_slots = [httparse::EMPTY_HEADER; 64];
            let mut parsed = httparse::Request::new(&mut hdr_slots);
            match parsed.parse(buf) {
                Ok(httparse::Status::Complete(n)) => {
                    let method = parsed.method.unwrap_or("").to_string();
                    let raw_target = parsed.path.unwrap_or("/");
                    let path = raw_target
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_string();
                    let http_minor = parsed.version.unwrap_or(1);
                    let headers: Vec<(String, String)> = parsed
                        .headers
                        .iter()
                        .map(|h| {
                            (
                                h.name.to_string(),
                                String::from_utf8_lossy(h.value).trim().to_string(),
                            )
                        })
                        .collect();
                    break (method, path, http_minor, headers, n);
                }
                Ok(httparse::Status::Partial) => {
                    if buf.len() >= MAX_HEADER_BYTES {
                        return Err(ApiError {
                            status: 431,
                            reason: "Request Header Fields Too Large",
                            message: format!("HTTP headers exceed {MAX_HEADER_BYTES} bytes"),
                            err_type: "invalid_request_error",
                            param: None,
                            code: Some("headers_too_large"),
                            allow: None,
                        });
                    }
                }
                Err(err) => {
                    return Err(ApiError::bad_request(
                        format!("Malformed HTTP request: {err}"),
                        None,
                    ));
                }
            }
        }

        match stream.read(&mut temp) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(ApiError::bad_request("Unexpected EOF while reading headers", None));
            }
            Ok(n) => buf.extend_from_slice(&temp[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock => {
                return Ok(None);
            }
            Err(_) => return Ok(None),
        }
    };

    buf.drain(0..header_end);

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    let mut conn_close = false;
    let mut conn_keep_alive = false;

    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("transfer-encoding") {
            if v.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
            {
                is_chunked = true;
            }
        } else if k.eq_ignore_ascii_case("content-length") {
            let parsed_len = v.parse::<usize>().map_err(|_| {
                ApiError::bad_request(format!("Invalid Content-Length header: {v}"), None)
            })?;
            content_length = Some(parsed_len);
        } else if k.eq_ignore_ascii_case("expect") {
            if v.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        } else if k.eq_ignore_ascii_case("connection") {
            for tok in v.split(',') {
                let t = tok.trim();
                if t.eq_ignore_ascii_case("close") {
                    conn_close = true;
                } else if t.eq_ignore_ascii_case("keep-alive") {
                    conn_keep_alive = true;
                }
            }
        }
    }

    let keep_alive = if http_minor == 0 {
        conn_keep_alive && !conn_close
    } else {
        !conn_close
    };

    let has_body = is_chunked || content_length.unwrap_or(0) > 0;
    if expect_continue && has_body && http_minor >= 1 {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let body = if is_chunked {
        read_chunked_body(stream, buf)?
    } else if let Some(len) = content_length {
        if len > MAX_BODY_BYTES {
            return Err(ApiError::payload_too_large(format!(
                "Request body ({len} bytes) exceeds limit ({MAX_BODY_BYTES} bytes)"
            )));
        }
        read_fixed_body(stream, buf, len)?
    } else {
        Vec::new()
    };

    Ok(Some(ParsedRequest {
        method,
        path,
        headers,
        body,
        keep_alive,
    }))
}

fn read_fixed_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    len: usize,
) -> Result<Vec<u8>, ApiError> {
    let mut temp = [0u8; 4096];
    while buf.len() < len {
        match stream.read(&mut temp) {
            Ok(0) => {
                return Err(ApiError::bad_request(
                    "Unexpected EOF while reading request body",
                    None,
                ));
            }
            Ok(n) => buf.extend_from_slice(&temp[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(ApiError::bad_request(
                    format!("Failed reading request body: {e}"),
                    None,
                ));
            }
        }
    }
    Ok(buf.drain(0..len).collect())
}

fn read_chunked_body(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Result<Vec<u8>, ApiError> {
    let mut body = Vec::new();
    let mut temp = [0u8; 4096];

    loop {
        let line_end = loop {
            if let Some(pos) = find_crlf(buf) {
                break pos;
            }
            if buf.len() > MAX_HEADER_BYTES {
                return Err(ApiError::bad_request("Chunk size line too long", None));
            }
            fill_buf(stream, buf, &mut temp)?;
        };

        let size_line = String::from_utf8_lossy(&buf[..line_end]).to_string();
        buf.drain(0..line_end + 2);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            ApiError::bad_request(format!("Invalid chunk size '{size_hex}'"), None)
        })?;

        if chunk_size == 0 {
            // Drain trailing headers until empty CRLF line.
            loop {
                let trailer_end = loop {
                    if let Some(pos) = find_crlf(buf) {
                        break pos;
                    }
                    if buf.len() > MAX_HEADER_BYTES {
                        return Err(ApiError::bad_request("Chunk trailers too long", None));
                    }
                    fill_buf(stream, buf, &mut temp)?;
                };
                buf.drain(0..trailer_end + 2);
                if trailer_end == 0 {
                    break;
                }
            }
            return Ok(body);
        }

        if body.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(ApiError::payload_too_large(format!(
                "Chunked request body exceeds limit ({MAX_BODY_BYTES} bytes)"
            )));
        }

        while buf.len() < chunk_size + 2 {
            fill_buf(stream, buf, &mut temp)?;
        }
        body.extend_from_slice(&buf[..chunk_size]);
        if &buf[chunk_size..chunk_size + 2] != b"\r\n" {
            return Err(ApiError::bad_request("Missing CRLF after chunk payload", None));
        }
        buf.drain(0..chunk_size + 2);
    }
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn fill_buf(stream: &mut TcpStream, buf: &mut Vec<u8>, temp: &mut [u8]) -> Result<(), ApiError> {
    loop {
        match stream.read(temp) {
            Ok(0) => {
                return Err(ApiError::bad_request(
                    "Unexpected EOF while reading chunked request body",
                    None,
                ));
            }
            Ok(n) => {
                buf.extend_from_slice(&temp[..n]);
                return Ok(());
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(ApiError::bad_request(
                    format!("Failed reading chunked request body: {e}"),
                    None,
                ));
            }
        }
    }
}

fn check_bearer_auth(req: &ParsedRequest, state: &ServerState) -> Result<(), ApiError> {
    let Some(expected) = state.api_key.as_deref() else {
        return Ok(());
    };
    let Some(auth) = req.header("authorization") else {
        return Err(ApiError::unauthorized(
            "Missing Authorization header (expected 'Bearer <api-key>')",
        ));
    };
    let mut parts = auth.splitn(2, ' ');
    let scheme = parts.next().unwrap_or("");
    let token = parts.next().unwrap_or("").trim();
    if !scheme.eq_ignore_ascii_case("bearer") || token != expected {
        return Err(ApiError::unauthorized("Invalid API key"));
    }
    Ok(())
}

fn dispatch_request(
    stream: &mut TcpStream,
    req: &ParsedRequest,
    state: &ServerState,
    worker_busy: &AtomicBool,
) -> bool {
    if req.method == "OPTIONS" {
        state.record_log(&req.method, &req.path, 204, "cors preflight");
        return write_empty_response(stream, 204, "No Content", "", req.keep_alive);
    }

    if req.path.starts_with("/v1/") {
        if let Err(err) = check_bearer_auth(req, state) {
            state.record_log(&req.method, &req.path, err.status, err.message.clone());
            return write_json_error(stream, &err, req.keep_alive);
        }
    }

    match req.path.as_str() {
        "/" | "/health" => match req.method.as_str() {
            "GET" => {
                state.record_log(&req.method, &req.path, 200, "ok");
                handle_health(stream, state, worker_busy, false, req.keep_alive)
            }
            "HEAD" => {
                state.record_log(&req.method, &req.path, 200, "ok");
                handle_health(stream, state, worker_busy, true, req.keep_alive)
            }
            _ => {
                let err = ApiError::method_not_allowed("GET, HEAD, OPTIONS");
                state.record_log(&req.method, &req.path, err.status, err.message.clone());
                write_json_error(stream, &err, req.keep_alive)
            }
        },
        "/v1/models" => match req.method.as_str() {
            "GET" => {
                state.record_log(&req.method, &req.path, 200, "list models");
                handle_list_models(stream, state, req.keep_alive)
            }
            _ => {
                let err = ApiError::method_not_allowed("GET, OPTIONS");
                state.record_log(&req.method, &req.path, err.status, err.message.clone());
                write_json_error(stream, &err, req.keep_alive)
            }
        },
        path if path.starts_with("/v1/models/") => {
            let model_id = &path["/v1/models/".len()..];
            if model_id.is_empty() || model_id.contains('/') {
                let err = ApiError::not_found(format!("Unknown endpoint: {}", req.path), None);
                state.record_log(&req.method, &req.path, err.status, err.message.clone());
                return write_json_error(stream, &err, req.keep_alive);
            }
            match req.method.as_str() {
                "GET" => {
                    let exists = model_ids(&state.meta).iter().any(|m| m == model_id);
                    state.record_log(
                        &req.method,
                        &req.path,
                        if exists { 200 } else { 404 },
                        model_id.to_string(),
                    );
                    handle_get_model(stream, state, model_id, req.keep_alive)
                }
                _ => {
                    let err = ApiError::method_not_allowed("GET, OPTIONS");
                    state.record_log(&req.method, &req.path, err.status, err.message.clone());
                    write_json_error(stream, &err, req.keep_alive)
                }
            }
        }
        "/v1/voices" | "/v1/audio/voices" => match req.method.as_str() {
            "GET" => {
                state.record_log(&req.method, &req.path, 200, "list voices");
                handle_list_voices(stream, state, req.keep_alive)
            }
            _ => {
                let err = ApiError::method_not_allowed("GET, OPTIONS");
                state.record_log(&req.method, &req.path, err.status, err.message.clone());
                write_json_error(stream, &err, req.keep_alive)
            }
        },
        "/v1/audio/speech" => match req.method.as_str() {
            "POST" => handle_audio_speech(stream, req, state),
            _ => {
                let err = ApiError::method_not_allowed("POST, OPTIONS");
                state.record_log(&req.method, &req.path, err.status, err.message.clone());
                write_json_error(stream, &err, req.keep_alive)
            }
        },
        _ => {
            let err = ApiError::not_found(format!("Unknown endpoint: {}", req.path), None);
            state.record_log(&req.method, &req.path, err.status, err.message.clone());
            write_json_error(stream, &err, req.keep_alive)
        }
    }
}

fn handle_health(
    stream: &mut TcpStream,
    state: &ServerState,
    worker_busy: &AtomicBool,
    head_only: bool,
    keep_alive: bool,
) -> bool {
    let ref_count = scan_ref_dir(&state.ref_dir).map(|v| v.len()).unwrap_or(0);
    let voices_count = ref_count + state.meta.builtin_speakers.len();
    let payload = json!({
        "status": "ok",
        "model": state.meta.model_id,
        "model_size": state.meta.model_size,
        "model_type": state.meta.model_type,
        "device": state.meta.device_name,
        "sample_rate": state.meta.sample_rate,
        "voices_count": voices_count,
        "busy": worker_busy.load(Ordering::Acquire) || state.busy.load(Ordering::Acquire),
        "queue_depth": state.queue_depth.load(Ordering::Relaxed),
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    if head_only {
        let headers = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: {}\r\n\
             {CORS_HEADERS}\r\n",
            bytes.len(),
            if keep_alive { "keep-alive" } else { "close" }
        );
        return stream.write_all(headers.as_bytes()).is_ok() && stream.flush().is_ok();
    }
    write_json_bytes(stream, 200, "OK", &bytes, "", keep_alive)
}

fn model_ids(meta: &ServerMeta) -> Vec<String> {
    let mut ids = Vec::with_capacity(1 + MODEL_ALIASES.len());
    ids.push(meta.model_id.clone());
    for alias in MODEL_ALIASES {
        if !ids.iter().any(|existing| existing == alias) {
            ids.push(alias.to_string());
        }
    }
    ids
}

fn model_object(id: &str, created: u64) -> serde_json::Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "qwentts-rs",
    })
}

fn handle_list_models(stream: &mut TcpStream, state: &ServerState, keep_alive: bool) -> bool {
    let data: Vec<serde_json::Value> = model_ids(&state.meta)
        .into_iter()
        .map(|id| model_object(&id, state.meta.created_unix))
        .collect();
    let payload = json!({
        "object": "list",
        "data": data,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    write_json_bytes(stream, 200, "OK", &bytes, "", keep_alive)
}

fn handle_get_model(
    stream: &mut TcpStream,
    state: &ServerState,
    id: &str,
    keep_alive: bool,
) -> bool {
    if model_ids(&state.meta).iter().any(|m| m == id) {
        let bytes = serde_json::to_vec(&model_object(id, state.meta.created_unix)).unwrap_or_default();
        write_json_bytes(stream, 200, "OK", &bytes, "", keep_alive)
    } else {
        write_json_error(
            stream,
            &ApiError::not_found(
                format!("The model '{id}' does not exist"),
                Some("model_not_found"),
            ),
            keep_alive,
        )
    }
}

fn handle_list_voices(stream: &mut TcpStream, state: &ServerState, keep_alive: bool) -> bool {
    let mut voices = Vec::new();
    match scan_ref_dir(&state.ref_dir) {
        Ok(presets) => {
            for p in presets {
                voices.push(VoiceInfo {
                    id: p.name.clone(),
                    name: p.name,
                    kind: "ref".to_string(),
                    has_spk: true,
                    has_rvq: true,
                    has_ref_text: !p.text.is_empty(),
                    frames: p.frames,
                    duration_sec: (p.frames as f64) / 12.5,
                });
            }
        }
        Err(err) => {
            return write_json_error(
                stream,
                &ApiError::server_error(format!("Failed to scan ref directory: {err:#}")),
                keep_alive,
            );
        }
    }
    for spk in &state.meta.builtin_speakers {
        voices.push(VoiceInfo {
            id: spk.name.clone(),
            name: spk.name.clone(),
            kind: "builtin".to_string(),
            has_spk: false,
            has_rvq: false,
            has_ref_text: false,
            frames: 0,
            duration_sec: 0.0,
        });
    }
    let payload = json!({ "voices": voices });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    write_json_bytes(stream, 200, "OK", &bytes, "", keep_alive)
}

fn resolve_voice(
    state: &ServerState,
    requested: Option<&str>,
) -> Result<(Option<VoiceCloneRef>, Option<String>), ApiError> {
    let presets = scan_ref_dir(&state.ref_dir)
        .map_err(|e| ApiError::server_error(format!("Failed to scan ref directory: {e:#}")))?;

    let load_named = |name: &str| -> Result<Option<(Option<VoiceCloneRef>, Option<String>)>, ApiError> {
        if presets.iter().any(|p| p.name == name) {
            let (spk, codes, frames, ref_txt) = load_voice_clone_ref(&state.ref_dir, name)
                .map_err(|e| {
                    ApiError::server_error(format!("Failed to load voice preset '{name}': {e:#}"))
                })?;
            return Ok(Some((
                Some(VoiceCloneRef {
                    ref_spk_emb: spk,
                    ref_codes: Some((codes, frames)),
                    ref_text: Some(ref_txt),
                }),
                None,
            )));
        }
        if let Some(spk) = state
            .meta
            .builtin_speakers
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
        {
            return Ok(Some((None, Some(spk.name.clone()))));
        }
        Ok(None)
    };

    let available_hint = || -> String {
        let mut names: Vec<String> = presets.iter().map(|p| p.name.clone()).collect();
        names.extend(state.meta.builtin_speakers.iter().map(|s| s.name.clone()));
        if names.is_empty() {
            "none (use `qwentts-rs add-ref` or omit voice)".to_string()
        } else {
            names.join(", ")
        }
    };

    let raw = requested.map(|s| s.trim()).unwrap_or("");
    if raw.is_empty() || raw.eq_ignore_ascii_case("default") {
        if let Some(ref dv) = state.default_voice {
            validate_voice_name(dv).map_err(|e| ApiError::bad_request(e.to_string(), Some("voice")))?;
            if let Some(resolved) = load_named(dv)? {
                return Ok(resolved);
            }
            return Err(ApiError::bad_request(
                format!(
                    "Configured default voice '{dv}' not found. Available voices: {}",
                    available_hint()
                ),
                Some("voice"),
            ));
        }
        return Ok((None, None));
    }

    validate_voice_name(raw).map_err(|e| ApiError::bad_request(e.to_string(), Some("voice")))?;

    if let Some(resolved) = load_named(raw)? {
        return Ok(resolved);
    }

    let lower = raw.to_ascii_lowercase();
    if OPENAI_VOICE_ALIASES.iter().any(|a| *a == lower) {
        if let Some(ref dv) = state.default_voice {
            if let Some(resolved) = load_named(dv)? {
                return Ok(resolved);
            }
        }
        if let Some(first_builtin) = state.meta.builtin_speakers.first() {
            return Ok((None, Some(first_builtin.name.clone())));
        }
        if let Some(first_preset) = presets.first() {
            if let Some(resolved) = load_named(&first_preset.name)? {
                return Ok(resolved);
            }
        }
        return Ok((None, None));
    }

    Err(ApiError::bad_request(
        format!(
            "Unknown voice '{raw}'. Available voices: {}",
            available_hint()
        ),
        Some("voice"),
    ))
}

fn build_synth_request(
    state: &ServerState,
    dto: SpeechRequest,
) -> Result<(SynthesizeRequest, AudioFormat, bool, usize), ApiError> {
    if dto.input.trim().is_empty() {
        return Err(ApiError::bad_request(
            "'input' must not be empty",
            Some("input"),
        ));
    }

    let format = match dto
        .response_format
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        None | Some("") | Some("wav") => AudioFormat::Wav,
        Some("pcm") => AudioFormat::Pcm,
        Some(other) => {
            return Err(ApiError::bad_request(
                format!(
                    "Unsupported response_format '{other}'. Supported formats: wav, pcm"
                ),
                Some("response_format"),
            ));
        }
    };

    if let Some(speed) = dto.speed {
        if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
            return Err(ApiError::bad_request(
                "'speed' must be a finite number between 0.25 and 4.0",
                Some("speed"),
            ));
        }
    }

    let want_stream = match dto
        .stream_format
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        None | Some("") => dto.stream.unwrap_or(false),
        Some("audio") => dto.stream.unwrap_or(true),
        Some(other) => {
            return Err(ApiError::bad_request(
                format!(
                    "Unsupported stream_format '{other}'. Supported stream_format: audio"
                ),
                Some("stream_format"),
            ));
        }
    };

    let chunk_frames = match dto.chunk_frames {
        Some(cf) if (1..=64).contains(&cf) => cf,
        Some(_) => {
            return Err(ApiError::bad_request(
                "'chunk_frames' must be between 1 and 64",
                Some("chunk_frames"),
            ));
        }
        None => state.default_stream_chunk_frames,
    };

    let mut sampling = state.meta.default_sampling.clone();
    if let Some(seed) = dto.seed {
        sampling.seed = seed;
    }

    if dto.greedy == Some(true) || dto.do_sample == Some(false) {
        sampling.do_sample = false;
        sampling.temperature = 0.0;
        sampling.subtalker_do_sample = false;
        sampling.subtalker_temperature = 0.0;
    } else if let Some(t) = dto.temperature {
        if !t.is_finite() || !(0.0..=5.0).contains(&t) {
            return Err(ApiError::bad_request(
                "'temperature' must be a finite number between 0.0 and 5.0",
                Some("temperature"),
            ));
        }
        sampling.do_sample = t > 0.0;
        sampling.temperature = t;
        sampling.subtalker_do_sample = t > 0.0;
        sampling.subtalker_temperature = t;
    } else if dto.do_sample == Some(true) {
        sampling.do_sample = true;
        sampling.subtalker_do_sample = true;
    }

    if let Some(k) = dto.top_k {
        sampling.top_k = k;
        sampling.subtalker_top_k = k;
    }
    if let Some(p) = dto.top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ApiError::bad_request(
                "'top_p' must be a finite number in (0.0, 1.0]",
                Some("top_p"),
            ));
        }
        sampling.top_p = p;
        sampling.subtalker_top_p = p;
    }
    if let Some(rp) = dto.repetition_penalty {
        if !rp.is_finite() || rp <= 0.0 {
            return Err(ApiError::bad_request(
                "'repetition_penalty' must be a finite number > 0.0",
                Some("repetition_penalty"),
            ));
        }
        sampling.repetition_penalty = rp;
    }
    if let Some(mt) = dto.max_tokens {
        if mt == 0 {
            return Err(ApiError::bad_request(
                "'max_tokens' must be >= 1",
                Some("max_tokens"),
            ));
        }
        sampling.max_new_tokens = mt.min(2048);
    }

    let (voice_clone, speaker) = resolve_voice(state, dto.voice.as_deref())?;
    let lang = dto
        .language
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_string();
    let instruct = dto
        .instructions
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let req = SynthesizeRequest {
        text: dto.input,
        lang,
        speaker,
        instruct,
        voice_clone,
        sampling,
        dump_dir: None,
    };

    Ok((req, format, want_stream, chunk_frames))
}

fn handle_audio_speech(stream: &mut TcpStream, http_req: &ParsedRequest, state: &ServerState) -> bool {
    let dto: SpeechRequest = match serde_json::from_slice(&http_req.body) {
        Ok(d) => d,
        Err(err) => {
            let api_err = ApiError::bad_request(format!("Invalid JSON body: {err}"), None);
            state.record_log(&http_req.method, &http_req.path, api_err.status, api_err.message.clone());
            return write_json_error(stream, &api_err, http_req.keep_alive);
        }
    };
    let req_voice_label = dto
        .voice
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();

    let (synth_req, format, want_stream, chunk_frames) = match build_synth_request(state, dto) {
        Ok(v) => v,
        Err(err) => {
            state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
            return write_json_error(stream, &err, http_req.keep_alive);
        }
    };
    let fmt_label = match format {
        AudioFormat::Wav => "wav",
        AudioFormat::Pcm => "pcm",
    };

    let _qguard = QueueGuard::new(&state.queue_depth);

    if !want_stream {
        let (resp_tx, resp_rx) = mpsc::channel();
        if !state.dispatcher.send(WorkerJob::Full {
            req: synth_req,
            resp_tx,
        }) {
            let err = ApiError::server_error("TTS engine worker is not running");
            state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
            return write_json_error(stream, &err, http_req.keep_alive);
        }

        let res = match resp_rx.recv() {
            Ok(Ok(r)) => r,
            Ok(Err(msg)) => {
                let err = ApiError::server_error(msg);
                state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
                return write_json_error(stream, &err, http_req.keep_alive);
            }
            Err(_) => {
                let err = ApiError::server_error("TTS engine worker disconnected");
                state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
                return write_json_error(stream, &err, http_req.keep_alive);
            }
        };

        state.record_log(
            &http_req.method,
            &http_req.path,
            200,
            format!(
                "voice={req_voice_label} {fmt_label} {:.2}s RTF={:.3}",
                res.stats.audio_sec, res.stats.rtf
            ),
        );

        let body = match format {
            AudioFormat::Wav => encode_wav_pcm16(&res.samples, res.sample_rate),
            AudioFormat::Pcm => pcm16_le_bytes(&res.samples),
        };
        let extra = format!(
            "X-Audio-Duration: {:.3}\r\n\
             X-Gen-Time-Ms: {:.1}\r\n\
             X-RTF: {:.3}\r\n\
             X-Frames: {}\r\n\
             X-Sample-Rate: {}\r\n",
            res.stats.audio_sec,
            res.stats.total_ms,
            res.stats.rtf,
            res.stats.n_frames,
            res.sample_rate
        );
        let headers = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: {}\r\n\
             Content-Length: {}\r\n\
             Connection: {}\r\n\
             {extra}{CORS_HEADERS}\r\n",
            format.content_type(),
            body.len(),
            if http_req.keep_alive {
                "keep-alive"
            } else {
                "close"
            }
        );
        return stream.write_all(headers.as_bytes()).is_ok()
            && stream.write_all(&body).is_ok()
            && stream.flush().is_ok();
    }

    // Streaming mode: wait for the first worker message before committing HTTP 200 headers.
    let t_start = Instant::now();
    let (event_tx, event_rx) = mpsc::channel();
    if !state.dispatcher.send(WorkerJob::Stream {
        req: synth_req,
        chunk_frames,
        event_tx,
    }) {
        let err = ApiError::server_error("TTS engine worker is not running");
        state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
        return write_json_error(stream, &err, http_req.keep_alive);
    }

    let first_msg = match event_rx.recv() {
        Ok(m) => m,
        Err(_) => {
            let err = ApiError::server_error("TTS engine worker disconnected");
            state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
            return write_json_error(stream, &err, http_req.keep_alive);
        }
    };

    if let StreamMessage::Error(msg) = first_msg {
        let err = ApiError::server_error(msg);
        state.record_log(&http_req.method, &http_req.path, err.status, err.message.clone());
        return write_json_error(stream, &err, http_req.keep_alive);
    }

    let ttfa_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    state.record_log(
        &http_req.method,
        &http_req.path,
        200,
        format!("voice={req_voice_label} {fmt_label} stream TTFA={ttfa_ms:.0}ms"),
    );
    let headers = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {}\r\n\
         Transfer-Encoding: chunked\r\n\
         Cache-Control: no-cache\r\n\
         Connection: {}\r\n\
         X-Sample-Rate: {}\r\n\
         X-TTFA-Ms: {:.1}\r\n\
         {CORS_HEADERS}\r\n",
        format.content_type(),
        if http_req.keep_alive {
            "keep-alive"
        } else {
            "close"
        },
        state.meta.sample_rate,
        ttfa_ms
    );
    if stream.write_all(headers.as_bytes()).is_err() {
        return false;
    }

    if format == AudioFormat::Wav {
        let wav_hdr = wav_pcm16_streaming_header(state.meta.sample_rate);
        if write_http_chunk(stream, &wav_hdr).is_err() {
            return false;
        }
    }

    match first_msg {
        StreamMessage::Chunk(samples) => {
            let pcm = pcm16_le_bytes(&samples);
            if !pcm.is_empty() && write_http_chunk(stream, &pcm).is_err() {
                return false;
            }
        }
        StreamMessage::Done => {
            let _ = stream.write_all(b"0\r\n\r\n");
            return stream.flush().is_ok();
        }
        StreamMessage::Error(_) => unreachable!(),
    }

    while let Ok(msg) = event_rx.recv() {
        match msg {
            StreamMessage::Chunk(samples) => {
                let pcm = pcm16_le_bytes(&samples);
                if !pcm.is_empty() && write_http_chunk(stream, &pcm).is_err() {
                    // Dropping event_rx signals the worker to cancel early.
                    return false;
                }
            }
            StreamMessage::Done => {
                return stream.write_all(b"0\r\n\r\n").is_ok() && stream.flush().is_ok();
            }
            StreamMessage::Error(err) => {
                if !state.quiet {
                    eprintln!("[Server] streaming synthesis error after headers sent: {err}");
                }
                return false;
            }
        }
    }

    // Worker exited unexpectedly without sending Done.
    false
}

fn write_http_chunk(stream: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    let prefix = format!("{:x}\r\n", data.len());
    stream.write_all(prefix.as_bytes())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn write_empty_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    extra_headers: &str,
    keep_alive: bool,
) -> bool {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Length: 0\r\n\
         Connection: {}\r\n\
         {extra_headers}{CORS_HEADERS}\r\n",
        if keep_alive { "keep-alive" } else { "close" }
    );
    stream.write_all(resp.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_json_bytes(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &[u8],
    extra_headers: &str,
    keep_alive: bool,
) -> bool {
    let headers = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: {}\r\n\
         {extra_headers}{CORS_HEADERS}\r\n",
        body.len(),
        if keep_alive { "keep-alive" } else { "close" }
    );
    stream.write_all(headers.as_bytes()).is_ok()
        && stream.write_all(body).is_ok()
        && stream.flush().is_ok()
}

fn write_json_error(stream: &mut TcpStream, err: &ApiError, keep_alive: bool) -> bool {
    let body = json!({
        "error": {
            "message": err.message,
            "type": err.err_type,
            "param": err.param,
            "code": err.code,
        }
    });
    let bytes = serde_json::to_vec(&body).unwrap_or_default();
    let extra = match err.allow {
        Some(allow) => format!("Allow: {allow}\r\n"),
        None => String::new(),
    };
    write_json_bytes(stream, err.status, err.reason, &bytes, &extra, keep_alive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ref_store::{save_voice_ref, RVQ_NUM_CODEBOOKS};
    use hound::{SampleFormat, WavReader};

    struct TestServer {
        addr: String,
        shutdown: Arc<AtomicBool>,
        accept_handle: Option<thread::JoinHandle<()>>,
        worker_handle: Option<thread::JoinHandle<()>>,
        ref_dir: PathBuf,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Release);
            let _ = TcpStream::connect(&self.addr);
            if let Some(h) = self.accept_handle.take() {
                let _ = h.join();
            }
            if let Some(h) = self.worker_handle.take() {
                let _ = h.join();
            }
            let _ = std::fs::remove_dir_all(&self.ref_dir);
        }
    }

    fn mock_sampling() -> SamplingParams {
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
            max_new_tokens: 512,
        }
    }

    fn start_test_server(
        tag: &str,
        api_key: Option<&str>,
        with_preset: bool,
    ) -> (TestServer, Arc<std::sync::Mutex<Vec<SynthesizeRequest>>>) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ref_dir = std::env::temp_dir().join(format!("qwentts_rs_srv_test_{tag}_{nanos}"));
        std::fs::create_dir_all(&ref_dir).unwrap();
        if with_preset {
            let spk = vec![0.1f32; 16];
            let rvq = vec![7i32; RVQ_NUM_CODEBOOKS * 10];
            save_voice_ref(&ref_dir, "vertin", &spk, &rvq, "hello ref").unwrap();
        }

        let (tx, rx) = mpsc::channel::<WorkerJob>();
        let captured = Arc::new(std::sync::Mutex::new(Vec::<SynthesizeRequest>::new()));
        let captured_w = Arc::clone(&captured);

        let worker_handle = thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    WorkerJob::Full { req, resp_tx } => {
                        captured_w.lock().unwrap().push(req);
                        let samples = vec![0.0f32, 0.25, -0.25, 0.5, -0.5, 0.1];
                        let stats = PerfStats {
                            n_frames: 2,
                            audio_sec: samples.len() as f64 / 24_000.0,
                            total_ms: 12.5,
                            rtf: 0.25,
                            ..Default::default()
                        };
                        let _ = resp_tx.send(Ok(FullResponse {
                            samples,
                            sample_rate: 24_000,
                            stats,
                        }));
                    }
                    WorkerJob::Stream {
                        req,
                        chunk_frames: _,
                        event_tx,
                    } => {
                        captured_w.lock().unwrap().push(req);
                        let c1 = vec![0.0f32, 0.25, -0.25];
                        let c2 = vec![0.5f32, -0.5, 0.1];
                        if event_tx.send(StreamMessage::Chunk(c1)).is_err() {
                            continue;
                        }
                        if event_tx.send(StreamMessage::Chunk(c2)).is_err() {
                            continue;
                        }
                        let _ = event_tx.send(StreamMessage::Done);
                    }
                }
            }
        });

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(ServerState {
            meta: ServerMeta {
                model_id: "qwen-talker-0.6b-base-Q8_0".to_string(),
                model_size: "0.6b".to_string(),
                model_type: "base".to_string(),
                device_name: "MockGPU".to_string(),
                sample_rate: 24_000,
                created_unix: 1700000000,
                default_sampling: mock_sampling(),
                builtin_speakers: vec![BuiltinSpeakerMeta {
                    name: "vivian".to_string(),
                }],
            },
            ref_dir: ref_dir.clone(),
            default_voice: None,
            api_key: api_key.map(|s| s.to_string()),
            default_stream_chunk_frames: 8,
            dispatcher: JobDispatcher::Channel(tx),
            quiet: true,
            log_tx: None,
            busy: AtomicBool::new(false),
            queue_depth: AtomicUsize::new(0),
            active_conns: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            ok_requests: AtomicU64::new(0),
            err_requests: AtomicU64::new(0),
        });

        let shutdown_srv = Arc::clone(&shutdown);
        let accept_handle = thread::spawn(move || {
            let _ = serve_listener(listener, state, shutdown_srv);
        });

        (
            TestServer {
                addr,
                shutdown,
                accept_handle: Some(accept_handle),
                worker_handle: Some(worker_handle),
                ref_dir,
            },
            captured,
        )
    }

    struct RawResp {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl RawResp {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    fn read_response_on_stream(stream: &mut TcpStream, buf: &mut Vec<u8>) -> RawResp {
        let mut tmp = [0u8; 4096];
        let (status, headers, header_end) = loop {
            if !buf.is_empty() {
                let mut slots = [httparse::EMPTY_HEADER; 64];
                let mut resp = httparse::Response::new(&mut slots);
                if let httparse::Status::Complete(n) = resp.parse(buf).unwrap() {
                    let status = resp.code.unwrap();
                    let headers = resp
                        .headers
                        .iter()
                        .map(|h| {
                            (
                                h.name.to_string(),
                                String::from_utf8_lossy(h.value).trim().to_string(),
                            )
                        })
                        .collect::<Vec<_>>();
                    break (status, headers, n);
                }
            }
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0, "unexpected EOF reading HTTP response headers");
            buf.extend_from_slice(&tmp[..n]);
        };
        buf.drain(0..header_end);

        let is_chunked = headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked"));
        let content_len = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map(|(_, v)| v.parse::<usize>().unwrap());

        let body = if is_chunked {
            let mut out = Vec::new();
            loop {
                let crlf = loop {
                    if let Some(p) = find_crlf(buf) {
                        break p;
                    }
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                };
                let sz_str = String::from_utf8_lossy(&buf[..crlf]).to_string();
                buf.drain(0..crlf + 2);
                let sz = usize::from_str_radix(sz_str.trim(), 16).unwrap();
                if sz == 0 {
                    while buf.len() < 2 {
                        let n = stream.read(&mut tmp).unwrap();
                        assert!(n > 0);
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    buf.drain(0..2);
                    break;
                }
                while buf.len() < sz + 2 {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                }
                out.extend_from_slice(&buf[..sz]);
                buf.drain(0..sz + 2);
            }
            out
        } else if let Some(len) = content_len {
            while buf.len() < len {
                let n = stream.read(&mut tmp).unwrap();
                assert!(n > 0);
                buf.extend_from_slice(&tmp[..n]);
            }
            buf.drain(0..len).collect()
        } else {
            Vec::new()
        };

        RawResp {
            status,
            headers,
            body,
        }
    }

    fn send_raw(addr: &str, req: &[u8]) -> RawResp {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req).unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        read_response_on_stream(&mut s, &mut buf)
    }

    fn post_json(addr: &str, path: &str, body: &str, extra_hdrs: &str) -> RawResp {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra_hdrs}\r\n{body}",
            body.len()
        );
        send_raw(addr, raw.as_bytes())
    }

    #[test]
    fn health_models_voices_and_cors() {
        let (srv, _) = start_test_server("meta", None, true);

        let health = send_raw(
            &srv.addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(health.status, 200);
        let hv: serde_json::Value = serde_json::from_slice(&health.body).unwrap();
        assert_eq!(hv["status"], "ok");
        assert_eq!(hv["voices_count"], 2);
        assert_eq!(hv["sample_rate"], 24_000);

        let models = send_raw(
            &srv.addr,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(models.status, 200);
        let mv: serde_json::Value = serde_json::from_slice(&models.body).unwrap();
        assert_eq!(mv["object"], "list");
        let ids: Vec<&str> = mv["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&"tts-1"));
        assert!(ids.contains(&"qwen3-tts"));

        let one = send_raw(
            &srv.addr,
            b"GET /v1/models/tts-1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(one.status, 200);

        let missing = send_raw(
            &srv.addr,
            b"GET /v1/models/unknown HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(missing.status, 404);

        for vp in ["/v1/voices", "/v1/audio/voices"] {
            let req = format!("GET {vp} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let voices = send_raw(&srv.addr, req.as_bytes());
            assert_eq!(voices.status, 200);
            let vv: serde_json::Value = serde_json::from_slice(&voices.body).unwrap();
            let list = vv["voices"].as_array().unwrap();
            assert_eq!(list.len(), 2);
            assert_eq!(list[0]["name"], "vertin");
            assert_eq!(list[0]["kind"], "ref");
            assert_eq!(list[1]["name"], "vivian");
            assert_eq!(list[1]["kind"], "builtin");
        }

        let opt = send_raw(
            &srv.addr,
            b"OPTIONS /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(opt.status, 204);
        assert_eq!(opt.header("access-control-allow-origin"), Some("*"));

        let wrong_method = send_raw(
            &srv.addr,
            b"GET /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(wrong_method.status, 405);
        assert!(wrong_method.header("allow").unwrap().contains("POST"));
    }

    #[test]
    fn bearer_auth_enforced_on_v1_only() {
        let (srv, _) = start_test_server("auth", Some("secret-123"), false);

        let health = send_raw(
            &srv.addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(health.status, 200);

        let no_auth = send_raw(
            &srv.addr,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(no_auth.status, 401);

        let bad_auth = send_raw(
            &srv.addr,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(bad_auth.status, 401);

        let ok_auth = send_raw(
            &srv.addr,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-123\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(ok_auth.status, 200);
    }

    #[test]
    fn speech_non_streaming_and_validation() {
        let (srv, captured) = start_test_server("speech", None, true);

        let wav_resp = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"model":"tts-1","input":"hello","voice":"alloy","temperature":0.7,"top_k":20,"top_p":0.9,"seed":7}"#,
            "",
        );
        assert_eq!(wav_resp.status, 200);
        assert_eq!(wav_resp.header("content-type"), Some("audio/wav"));
        assert!(wav_resp.header("x-rtf").is_some());
        assert!(wav_resp.header("x-audio-duration").is_some());
        assert_eq!(wav_resp.header("x-sample-rate"), Some("24000"));
        assert_eq!(wav_resp.header("x-frames"), Some("2"));

        let mut reader = WavReader::new(io::Cursor::new(&wav_resp.body)).unwrap();
        assert_eq!(reader.spec().sample_rate, 24_000);
        assert_eq!(reader.spec().sample_format, SampleFormat::Int);
        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded.len(), 6);

        // Verify sampling overrides & OpenAI alias fallback ("alloy" -> first builtin "vivian")
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].speaker.as_deref(), Some("vivian"));
        assert_eq!(reqs[0].sampling.seed, 7);
        assert_eq!(reqs[0].sampling.top_k, 20);
        assert!((reqs[0].sampling.temperature - 0.7).abs() < 1e-6);
        assert!((reqs[0].sampling.top_p - 0.9).abs() < 1e-6);
        drop(reqs);

        let pcm_resp = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"hello","voice":"vertin","response_format":"pcm"}"#,
            "",
        );
        assert_eq!(pcm_resp.status, 200);
        assert_eq!(pcm_resp.header("content-type"), Some("audio/pcm"));
        assert_eq!(pcm_resp.body.len(), 12);
        assert_eq!(&pcm_resp.body[..], &wav_resp.body[44..]);

        let empty = post_json(&srv.addr, "/v1/audio/speech", r#"{"input":"   "}"#, "");
        assert_eq!(empty.status, 400);

        let mp3 = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"hi","response_format":"mp3"}"#,
            "",
        );
        assert_eq!(mp3.status, 400);
        assert!(String::from_utf8_lossy(&mp3.body).contains("wav, pcm"));

        let bad_voice = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"hi","voice":"does-not-exist"}"#,
            "",
        );
        assert_eq!(bad_voice.status, 400);

        let traversal = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"hi","voice":"../secret"}"#,
            "",
        );
        assert_eq!(traversal.status, 400);
    }

    #[test]
    fn speech_streaming_pcm_and_wav() {
        let (srv, _) = start_test_server("stream", None, false);

        let pcm_resp = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"stream me","response_format":"pcm","stream":true}"#,
            "",
        );
        assert_eq!(pcm_resp.status, 200);
        assert_eq!(pcm_resp.header("transfer-encoding"), Some("chunked"));
        assert_eq!(pcm_resp.header("content-type"), Some("audio/pcm"));
        assert!(pcm_resp.header("x-ttfa-ms").is_some());
        let expected = pcm16_le_bytes(&[0.0, 0.25, -0.25, 0.5, -0.5, 0.1]);
        assert_eq!(pcm_resp.body, expected);

        let wav_resp = post_json(
            &srv.addr,
            "/v1/audio/speech",
            r#"{"input":"stream wav","response_format":"wav","stream_format":"audio"}"#,
            "",
        );
        assert_eq!(wav_resp.status, 200);
        assert_eq!(wav_resp.header("transfer-encoding"), Some("chunked"));
        assert_eq!(wav_resp.header("content-type"), Some("audio/wav"));
        assert_eq!(&wav_resp.body[..44], &wav_pcm16_streaming_header(24_000)[..]);
        assert_eq!(&wav_resp.body[44..], &expected[..]);
    }

    #[test]
    fn keep_alive_chunked_request_and_expect_continue() {
        let (srv, _) = start_test_server("http11", None, false);

        // Two sequential requests over one keep-alive connection.
        let mut s = TcpStream::connect(&srv.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut buf = Vec::new();
        s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let r1 = read_response_on_stream(&mut s, &mut buf);
        assert_eq!(r1.status, 200);

        s.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let r2 = read_response_on_stream(&mut s, &mut buf);
        assert_eq!(r2.status, 200);

        // Chunked request body.
        let part1 = r#"{"input":"chun"#;
        let part2 = r#"ked","response_format":"pcm"}"#;
        let chunked_req = format!(
            "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{part1}\r\n{:x}\r\n{part2}\r\n0\r\n\r\n",
            part1.len(),
            part2.len()
        );
        let r3 = send_raw(&srv.addr, chunked_req.as_bytes());
        assert_eq!(r3.status, 200);
        assert_eq!(r3.body.len(), 12);

        // Expect: 100-continue.
        let body = r#"{"input":"continue","response_format":"pcm"}"#;
        let mut s2 = TcpStream::connect(&srv.addr).unwrap();
        s2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let hdr = format!(
            "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n",
            body.len()
        );
        s2.write_all(hdr.as_bytes()).unwrap();
        s2.flush().unwrap();
        let mut interim = [0u8; 64];
        let n = s2.read(&mut interim).unwrap();
        assert!(
            std::str::from_utf8(&interim[..n])
                .unwrap()
                .starts_with("HTTP/1.1 100 Continue"),
            "unexpected interim response: {:?}",
            &interim[..n]
        );
        s2.write_all(body.as_bytes()).unwrap();
        s2.flush().unwrap();
        let mut b2 = Vec::new();
        let r4 = read_response_on_stream(&mut s2, &mut b2);
        assert_eq!(r4.status, 200);
        assert_eq!(r4.body.len(), 12);
    }

    #[test]
    fn embedded_server_start_stop_and_metrics() {
        let (tx, rx) = mpsc::channel::<WorkerJob>();
        let worker = thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                job.fail("mock error");
            }
        });
        let (log_tx, log_rx) = mpsc::channel::<ServerRequestLog>();
        let meta = ServerMeta {
            model_id: "mock-tts".to_string(),
            model_size: "0.6b".to_string(),
            model_type: "base".to_string(),
            device_name: "MockGPU".to_string(),
            sample_rate: 24_000,
            created_unix: 1700000000,
            default_sampling: mock_sampling(),
            builtin_speakers: Vec::new(),
        };
        let dispatch = Arc::new(move |job: WorkerJob| tx.send(job).is_ok());
        let opts = EmbeddedServerOptions {
            host: "127.0.0.1".to_string(),
            port: 0,
            ref_dir: PathBuf::from("./nonexistent_ref_dir_test"),
            default_voice: None,
            api_key: None,
            stream_chunk_frames: 8,
        };
        let mut handle = EmbeddedServerHandle::start(
            opts,
            meta,
            dispatch,
            Arc::new(AtomicBool::new(false)),
            log_tx,
        )
        .unwrap();
        let addr = handle.bind_addr().to_string();

        let r_ok = send_raw(
            &addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(r_ok.status, 200);

        let r_err = post_json(&addr, "/v1/audio/speech", r#"{"input":"hi"}"#, "");
        assert_eq!(r_err.status, 500);

        let snap = handle.snapshot();
        assert_eq!(snap.total_requests, 2);
        assert_eq!(snap.ok_requests, 1);
        assert_eq!(snap.err_requests, 1);

        let l1 = log_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(l1.status, 200);
        let l2 = log_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(l2.status, 500);

        // Stop releases TCP port immediately so rebinding the exact address succeeds.
        handle.stop();
        let rebind = TcpListener::bind(&addr);
        assert!(rebind.is_ok(), "port {addr} was not released after stop()");
        drop(rebind);
        drop(worker);
    }

    #[test]
    fn server_args_resolve_with_config_fallback() {
        let mut cfg = AppConfig::default();
        cfg.paths.model = Some(PathBuf::from("cfg_model.gguf"));
        cfg.paths.codec = Some(PathBuf::from("cfg_codec.gguf"));
        cfg.paths.ref_dir = PathBuf::from("./cfg_ref");
        cfg.device.index = 2;
        cfg.device.max_seq_len = 2048;
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = 9100;
        cfg.server.stream_chunk_frames = 10;

        let resolved = ServerArgs {
            port: Some(9200),
            ..Default::default()
        }
        .resolve(&cfg)
        .unwrap();
        assert_eq!(resolved.model, PathBuf::from("cfg_model.gguf"));
        assert_eq!(resolved.codec, PathBuf::from("cfg_codec.gguf"));
        assert_eq!(resolved.ref_dir, PathBuf::from("./cfg_ref"));
        assert_eq!(resolved.device, 2);
        assert_eq!(resolved.max_seq_len, 2048);
        assert_eq!(resolved.host, "127.0.0.1");
        assert_eq!(resolved.port, 9200); // CLI override wins
        assert_eq!(resolved.stream_chunk_frames, 10);

        let empty_cfg = AppConfig::default();
        assert!(ServerArgs::default().resolve(&empty_cfg).is_err());
    }
}
