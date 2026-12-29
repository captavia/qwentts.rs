//! Dedicated single-thread CUDA worker shared by TUI synthesis, voice extraction,
//! and the embedded OpenAI-compatible HTTP server.

use crate::pipeline::{
    extract_voice_ref_standalone, EngineConfig, PerfStats, SamplingParams, SynthesizeEvent,
    SynthesizeRequest, TtsEngine, VoiceCloneRef,
};
use crate::ref_store::save_voice_ref;
use crate::server::{execute_worker_job, ServerMeta, WorkerJob};
use crate::tui::playback::local_hms;
use crate::wav::write_wav_pcm16;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

#[derive(Debug, Clone)]
pub(crate) struct JobRecord {
    pub id: usize,
    pub timestamp: String,
    pub voice: String,
    pub lang: String,
    pub text: String,
    pub out_path: PathBuf,
    pub stats: PerfStats,
}

pub(crate) enum UiCmd {
    LoadEngine {
        model: PathBuf,
        codec: PathBuf,
        device: usize,
        max_seq_len: usize,
    },
    Synthesize {
        job_id: usize,
        text: String,
        lang: String,
        voice_name: String,
        voice_clone: Option<VoiceCloneRef>,
        sampling: SamplingParams,
        out_path: PathBuf,
    },
    ExtractRef {
        name: String,
        wav_path: PathBuf,
        ref_text: String,
        model: PathBuf,
        codec: PathBuf,
        ref_dir: PathBuf,
        device: usize,
    },
    HttpJob(WorkerJob),
    PollMem,
    Shutdown,
}

pub(crate) enum UiEvent {
    EngineReady {
        device_name: String,
        model_summary: String,
        free_bytes: usize,
        total_bytes: usize,
        default_sampling: SamplingParams,
        server_meta: ServerMeta,
    },
    EngineError(String),
    MemUpdate {
        free_bytes: usize,
        total_bytes: usize,
    },
    JobEvent(SynthesizeEvent),
    JobDone(JobRecord),
    JobFailed(String),
    RefExtractProgress(String),
    RefExtracted {
        name: String,
        frames: usize,
        audio_sec: f64,
    },
    RefExtractFailed(String),
}

pub(crate) fn spawn_engine_worker(
    cmd_rx: mpsc::Receiver<UiCmd>,
    evt_tx: mpsc::Sender<UiEvent>,
    worker_busy: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("tui-engine-worker".to_string())
        .spawn(move || {
            let mut engine: Option<TtsEngine> = None;
            let mut loaded_device: Option<usize> = None;

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    UiCmd::Shutdown => break,
                    UiCmd::LoadEngine {
                        model,
                        codec,
                        device,
                        max_seq_len,
                    } => {
                        worker_busy.store(true, Ordering::Release);
                        // Drop the old engine BEFORE loading the new one to avoid VRAM doubling.
                        engine = None;
                        loaded_device = None;

                        let mut ecfg = EngineConfig::new(&model, &codec);
                        ecfg.device_id = device;
                        ecfg.max_seq_len = max_seq_len;
                        ecfg.quiet = true;

                        match TtsEngine::load(ecfg) {
                            Ok(e) => {
                                let device_name = e
                                    .device_name()
                                    .unwrap_or_else(|_| format!("CUDA:{device}"));
                                let (free_bytes, total_bytes) = e.mem_info().unwrap_or((0, 0));
                                let model_summary = e.model_info_summary();
                                let default_sampling = e.default_sampling();
                                let server_meta = ServerMeta::from_engine(&e, &model);
                                loaded_device = Some(device);
                                engine = Some(e);
                                let _ = evt_tx.send(UiEvent::EngineReady {
                                    device_name,
                                    model_summary,
                                    free_bytes,
                                    total_bytes,
                                    default_sampling,
                                    server_meta,
                                });
                            }
                            Err(err) => {
                                let _ = evt_tx.send(UiEvent::EngineError(format!("{err:#}")));
                            }
                        }
                        worker_busy.store(false, Ordering::Release);
                    }
                    UiCmd::PollMem => {
                        if let Some(ref eng) = engine {
                            if let Ok((free_bytes, total_bytes)) = eng.mem_info() {
                                let _ = evt_tx.send(UiEvent::MemUpdate {
                                    free_bytes,
                                    total_bytes,
                                });
                            }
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
                        let Some(ref mut eng) = engine else {
                            let _ = evt_tx
                                .send(UiEvent::JobFailed("engine is not loaded".to_string()));
                            continue;
                        };
                        worker_busy.store(true, Ordering::Release);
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
                        match eng.synthesize(&req, Some(&mut cb)) {
                            Ok(res) => {
                                if let Err(err) =
                                    write_wav_pcm16(&out_path, &res.samples, res.sample_rate)
                                {
                                    let _ = evt_tx.send(UiEvent::JobFailed(format!(
                                        "write WAV failed: {err:#}"
                                    )));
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
                        if let Ok((free_bytes, total_bytes)) = eng.mem_info() {
                            let _ = evt_tx.send(UiEvent::MemUpdate {
                                free_bytes,
                                total_bytes,
                            });
                        }
                        worker_busy.store(false, Ordering::Release);
                    }
                    UiCmd::ExtractRef {
                        name,
                        wav_path,
                        ref_text,
                        model,
                        codec,
                        ref_dir,
                        device,
                    } => {
                        worker_busy.store(true, Ordering::Release);
                        let tx_prog = evt_tx.clone();
                        let mut on_phase = |phase: &str| {
                            let _ = tx_prog.send(UiEvent::RefExtractProgress(phase.to_string()));
                        };
                        let res = match (&mut engine, loaded_device) {
                            (Some(eng), Some(ld)) if ld == device => {
                                eng.extract_voice_ref_files(&model, &codec, &wav_path, &mut on_phase)
                            }
                            _ => extract_voice_ref_standalone(
                                device,
                                &model,
                                &codec,
                                &wav_path,
                                &mut on_phase,
                            ),
                        };
                        match res {
                            Ok((spk, rvq, frames, audio_sec)) => {
                                match save_voice_ref(&ref_dir, &name, &spk, &rvq, &ref_text) {
                                    Ok(_) => {
                                        let _ = evt_tx.send(UiEvent::RefExtracted {
                                            name,
                                            frames,
                                            audio_sec,
                                        });
                                    }
                                    Err(err) => {
                                        let _ = evt_tx.send(UiEvent::RefExtractFailed(format!(
                                            "save preset failed: {err:#}"
                                        )));
                                    }
                                }
                            }
                            Err(err) => {
                                let _ =
                                    evt_tx.send(UiEvent::RefExtractFailed(format!("{err:#}")));
                            }
                        }
                        if let Some(ref eng) = engine {
                            if let Ok((free_bytes, total_bytes)) = eng.mem_info() {
                                let _ = evt_tx.send(UiEvent::MemUpdate {
                                    free_bytes,
                                    total_bytes,
                                });
                            }
                        }
                        worker_busy.store(false, Ordering::Release);
                    }
                    UiCmd::HttpJob(job) => {
                        let Some(ref mut eng) = engine else {
                            job.fail("TTS engine is not loaded");
                            continue;
                        };
                        worker_busy.store(true, Ordering::Release);
                        execute_worker_job(eng, job);
                        if let Ok((free_bytes, total_bytes)) = eng.mem_info() {
                            let _ = evt_tx.send(UiEvent::MemUpdate {
                                free_bytes,
                                total_bytes,
                            });
                        }
                        worker_busy.store(false, Ordering::Release);
                    }
                }
            }
        })
        .expect("failed to spawn tui-engine-worker thread")
}
