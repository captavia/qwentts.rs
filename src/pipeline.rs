use crate::bpe::BpeTokenizer;
use crate::cuda::CudaRuntime;
use crate::gguf::{GgufFile, TalkerCpuTables};
use crate::model::code_predictor::CodePredictorModel;
use crate::model::codec_decoder::{CodecDecoder, TOKENIZER_SAMPLE_RATE};
use crate::model::talker::TalkerModel;
use crate::prompt::build_prompt;
use anyhow::{bail, Result};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub talker_model: PathBuf,
    pub codec_model: PathBuf,
    pub device_id: usize,
    pub max_seq_len: usize,
    pub quiet: bool,
}

impl EngineConfig {
    pub fn new(talker_model: impl Into<PathBuf>, codec_model: impl Into<PathBuf>) -> Self {
        Self {
            talker_model: talker_model.into(),
            codec_model: codec_model.into(),
            device_id: 0,
            max_seq_len: 4096,
            quiet: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_do_sample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub seed: u64,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct VoiceCloneRef {
    pub ref_spk_emb: Vec<f32>,
    /// Packed [K, T] row-major codes and frame count T
    pub ref_codes: Option<(Vec<i32>, usize)>,
    pub ref_text: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SynthesizeRequest {
    pub text: String,
    pub lang: String,
    pub speaker: Option<String>,
    pub instruct: Option<String>,
    pub voice_clone: Option<VoiceCloneRef>,
    pub sampling: SamplingParams,
    pub dump_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub enum SynthesizeEvent {
    PromptBuilt { t_ctx: usize, elapsed_ms: f64 },
    PrefillDone { t_ctx: usize, elapsed_ms: f64 },
    FrameGenerated { step: usize, c0: i32, elapsed_ms: f64 },
    CodecStarted { n_frames: usize },
    AudioReady { n_samples: usize, sample_rate: u32 },
}

#[derive(Debug, Clone, Default)]
pub struct PerfStats {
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

#[derive(Debug, Clone)]
pub struct SynthesizeResult {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub codes: Vec<[i32; 16]>,
    pub stats: PerfStats,
}

pub struct TtsEngine {
    rt: CudaRuntime,
    talker_tables: TalkerCpuTables,
    tok: BpeTokenizer,
    quiet: bool,
    pub talker: TalkerModel,
    pub code_predictor: CodePredictorModel,
    pub codec_decoder: CodecDecoder,
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<()> {
    let mut f = fs::File::create(path)?;
    for &v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

impl TtsEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let rt = CudaRuntime::new(cfg.device_id)?;
        let talker_gf = GgufFile::open(&cfg.talker_model)?;
        let arch = talker_gf.get_str("general.architecture")?;
        if arch != "qwen3-tts" {
            bail!("unexpected talker architecture '{arch}', expected 'qwen3-tts'");
        }
        let tok = BpeTokenizer::from_gguf(&talker_gf)?;
        let mut talker = TalkerModel::load(&rt, &talker_gf, cfg.max_seq_len)?;
        let code_predictor = CodePredictorModel::load(&rt, &talker_gf)?;
        let mut rt = rt;
        talker.register_cp_embeddings(&rt, &code_predictor.codec_embds)?;
        talker.warm_prompt_cache(&mut rt, &talker_gf)?;
        // Keep only a sub-range mmap for text_embd + codec_embd bytes; drop full ~700+ MB mmap.
        let talker_tables = TalkerCpuTables::from_gguf(&cfg.talker_model, &talker_gf)?;
        drop(talker_gf);

        let codec_gf = GgufFile::open(&cfg.codec_model)?;
        let codec_decoder = CodecDecoder::load(&rt, &codec_gf)?;
        drop(codec_gf);

        if !cfg.quiet {
            eprintln!(
                "[Engine] Loaded in {:.1} ms (talker={} {} {}L, code_pred={}L, codec_tfm={}L | sm={} L2={:.0}MiB cp_l2_pin={:.1}MiB)",
                t0.elapsed().as_secs_f64() * 1000.0,
                talker.model_size,
                talker.model_type,
                talker.num_layers,
                code_predictor.num_layers,
                codec_decoder.tfm_layers,
                rt.sm_count,
                rt.l2_cache_bytes as f64 / (1024.0 * 1024.0),
                code_predictor.l2_pinned_bytes as f64 / (1024.0 * 1024.0),
            );
        }

        Ok(Self {
            rt,
            talker_tables,
            tok,
            quiet: cfg.quiet,
            talker,
            code_predictor,
            codec_decoder,
        })
    }

    /// Returns `(free_bytes, total_bytes)` on the active CUDA device.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.rt.mem_info()
    }

    /// Returns the active CUDA device name.
    pub fn device_name(&self) -> Result<String> {
        self.rt.device_name()
    }

    /// Short human-readable summary of loaded models.
    pub fn model_info_summary(&self) -> String {
        format!(
            "talker={} {} {}L | cp={}L | codec_tfm={}L",
            self.talker.model_size,
            self.talker.model_type,
            self.talker.num_layers,
            self.code_predictor.num_layers,
            self.codec_decoder.tfm_layers
        )
    }

    pub fn default_sampling(&self) -> SamplingParams {
        let d = &self.talker.gen_defaults;
        SamplingParams {
            do_sample: d.do_sample,
            temperature: d.temperature,
            top_k: d.top_k,
            top_p: d.top_p,
            repetition_penalty: d.repetition_penalty,
            subtalker_do_sample: d.subtalker_do_sample,
            subtalker_temperature: d.subtalker_temperature,
            subtalker_top_k: d.subtalker_top_k,
            subtalker_top_p: d.subtalker_top_p,
            seed: 42,
            max_new_tokens: d.max_new_tokens.min(2048),
        }
    }

    pub fn decode_codes_only(&mut self, codes_kt: &[i32], t: usize) -> Result<Vec<f32>> {
        self.codec_decoder.decode_codes(&mut self.rt, codes_kt, t)
    }

    pub fn synthesize(
        &mut self,
        req: &SynthesizeRequest,
        mut on_event: Option<&mut dyn FnMut(SynthesizeEvent)>,
    ) -> Result<SynthesizeResult> {
        let t_total = Instant::now();
        let mut stats = PerfStats::default();

        let ref_spk_emb = req.voice_clone.as_ref().map(|v| v.ref_spk_emb.as_slice());
        let ref_codes = req
            .voice_clone
            .as_ref()
            .and_then(|v| v.ref_codes.as_ref().map(|(c, t)| (c.as_slice(), *t)));
        let ref_text = req
            .voice_clone
            .as_ref()
            .and_then(|v| v.ref_text.as_deref())
            .unwrap_or("");

        if let Some(spk) = ref_spk_emb {
            if spk.len() != self.talker.hidden_size {
                bail!(
                    "ref_spk_emb dim {} != talker hidden {}",
                    spk.len(),
                    self.talker.hidden_size
                );
            }
        }

        let t_build = Instant::now();
        let prompt = build_prompt(
            &mut self.rt,
            &self.talker_tables,
            &mut self.talker,
            &self.code_predictor.codec_embds,
            &self.tok,
            &req.text,
            &req.lang,
            req.instruct.as_deref().unwrap_or(""),
            req.speaker.as_deref().unwrap_or(""),
            ref_spk_emb,
            ref_text,
            ref_codes,
        )?;
        stats.prompt_build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        if !self.quiet {
            eprintln!(
                "[Prompt] Built: {} ids, N_text={}, T_ctx={}, T_trailing={}, icl={}",
                prompt.prompt_ids.len(),
                prompt.n_text,
                prompt.t_ctx,
                prompt.t_trailing,
                !ref_text.is_empty() && ref_codes.is_some()
            );
        }

        if let Some(cb) = on_event.as_deref_mut() {
            cb(SynthesizeEvent::PromptBuilt {
                t_ctx: prompt.t_ctx,
                elapsed_ms: stats.prompt_build_ms,
            });
        }

        if let Some(ref dump_dir) = req.dump_dir {
            fs::create_dir_all(dump_dir)?;
            let ids_txt = prompt
                .prompt_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            fs::write(dump_dir.join("prompt_ids.txt"), ids_txt + "\n")?;
            write_f32_bin(&dump_dir.join("input_embed.bin"), &prompt.input_embed)?;
        }

        // Prefill (logits stay on device — zero D2H stall before sampling)
        let t_prefill = Instant::now();
        self.talker
            .prefill_device(&mut self.rt, &prompt.input_embed, prompt.t_ctx)?;
        stats.prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        if let Some(ref dump_dir) = req.dump_dir {
            let logits = self.rt.stream.clone_dtoh(&self.talker.d_logits)?;
            write_f32_bin(&dump_dir.join("logits_prefill.bin"), &logits)?;
        }

        if let Some(cb) = on_event.as_deref_mut() {
            cb(SynthesizeEvent::PrefillDone {
                t_ctx: prompt.t_ctx,
                elapsed_ms: stats.prefill_ms,
            });
        }

        let sp = &req.sampling;
        let talker_temp = if sp.do_sample { sp.temperature } else { 0.0 };
        let subtk_temp = if sp.subtalker_do_sample {
            sp.subtalker_temperature
        } else {
            0.0
        };
        let vocab = self.talker.vocab_size;
        let eos_id = self.talker.codec_specials.eos_id;
        let num_groups = self.talker.num_code_groups;

        self.talker.prepare_decode_utterance(
            &self.rt,
            &prompt.trailing_text_hidden,
            prompt.t_trailing,
            &prompt.tts_pad_embed,
        )?;
        self.code_predictor.prepare_utterance(
            &self.rt,
            sp.seed,
            talker_temp,
            sp.top_k,
            sp.top_p,
            sp.repetition_penalty,
            subtk_temp,
            sp.subtalker_top_k,
            sp.subtalker_top_p,
            vocab,
        )?;

        let mut all_codes: Vec<[i32; 16]> = Vec::with_capacity(sp.max_new_tokens);

        for step in 0..sp.max_new_tokens {
            let t_cp = Instant::now();
            let codes = self.code_predictor.sample_c0_and_predict_frame(
                &mut self.rt,
                &self.talker.d_logits,
                &self.talker.hidden_bridge,
                &self.talker.d_step,
                &self.talker.codec_embd,
                vocab,
                eos_id,
            )?;
            stats.code_predictor_ms += t_cp.elapsed().as_secs_f64() * 1000.0;
            let c0 = codes[0];

            if !self.quiet && step < 4 {
                eprintln!("[Sample] step={step} c0={c0} subseq={}", step * 16);
            }
            if c0 == eos_id {
                if !self.quiet {
                    eprintln!("[Pipeline] EOS at step {step}");
                }
                break;
            }

            if step + 1 < sp.max_new_tokens {
                let t_tk = Instant::now();
                self.talker.launch_decode_step_async(
                    &mut self.rt,
                    &self.code_predictor.d_codes,
                    &self.code_predictor.codec_embds,
                )?;
                stats.talker_decode_ms += t_tk.elapsed().as_secs_f64() * 1000.0;
            }

            all_codes.push(codes);

            if let Some(cb) = on_event.as_deref_mut() {
                cb(SynthesizeEvent::FrameGenerated {
                    step,
                    c0,
                    elapsed_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }

        stats.n_frames = all_codes.len();

        if let Some(ref dump_dir) = req.dump_dir {
            let mut txt = String::new();
            for row in &all_codes {
                let line = row
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                txt.push_str(&line);
                txt.push('\n');
            }
            fs::write(dump_dir.join("codes.txt"), txt)?;
        }

        let samples = if all_codes.is_empty() {
            Vec::new()
        } else {
            let mut gen_kt = vec![0i32; num_groups * all_codes.len()];
            let t_gen = all_codes.len();
            for k in 0..num_groups {
                let dst_row = &mut gen_kt[k * t_gen..(k + 1) * t_gen];
                for (t, frame) in all_codes.iter().enumerate() {
                    dst_row[t] = frame[k];
                }
            }
            if let Some(cb) = on_event.as_deref_mut() {
                cb(SynthesizeEvent::CodecStarted { n_frames: t_gen });
            }
            let t_codec = Instant::now();
            let audio = self
                .codec_decoder
                .decode_with_icl_ref(&mut self.rt, ref_codes, &gen_kt, t_gen)?;
            stats.codec_decode_ms = t_codec.elapsed().as_secs_f64() * 1000.0;
            audio
        };

        stats.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        stats.audio_sec = (samples.len() as f64) / (TOKENIZER_SAMPLE_RATE as f64);
        stats.rtf = if stats.audio_sec > 0.0 {
            (stats.total_ms / 1000.0) / stats.audio_sec
        } else {
            0.0
        };

        if let Some(cb) = on_event.as_deref_mut() {
            cb(SynthesizeEvent::AudioReady {
                n_samples: samples.len(),
                sample_rate: TOKENIZER_SAMPLE_RATE,
            });
        }

        if !self.quiet {
            eprintln!(
                "[Perf] build={:.1}ms prefill={:.1}ms talker={:.1}ms ({:.2}ms/f) cp={:.1}ms ({:.2}ms/f) codec={:.1}ms total={:.1}ms frames={} audio={:.2}s RTF={:.3}",
                stats.prompt_build_ms,
                stats.prefill_ms,
                stats.talker_decode_ms,
                if stats.n_frames > 0 { stats.talker_decode_ms / stats.n_frames as f64 } else { 0.0 },
                stats.code_predictor_ms,
                if stats.n_frames > 0 { stats.code_predictor_ms / stats.n_frames as f64 } else { 0.0 },
                stats.codec_decode_ms,
                stats.total_ms,
                stats.n_frames,
                stats.audio_sec,
                stats.rtf,
            );
        }

        Ok(SynthesizeResult {
            samples,
            sample_rate: TOKENIZER_SAMPLE_RATE,
            codes: all_codes,
            stats,
        })
    }

    /// Synthesize speech incrementally, invoking `on_chunk` with decoded 24 kHz mono f32 PCM
    /// every `chunk_frames` (clamped to `1..=64`). Returning `Ok(false)` cancels generation early.
    pub fn synthesize_stream<F>(
        &mut self,
        req: &SynthesizeRequest,
        chunk_frames: usize,
        mut on_chunk: F,
    ) -> Result<PerfStats>
    where
        F: FnMut(&[f32]) -> Result<bool>,
    {
        let t_total = Instant::now();
        let mut stats = PerfStats::default();
        let chunk_frames = chunk_frames.clamp(1, 64);

        let ref_spk_emb = req.voice_clone.as_ref().map(|v| v.ref_spk_emb.as_slice());
        let ref_codes = req
            .voice_clone
            .as_ref()
            .and_then(|v| v.ref_codes.as_ref().map(|(c, t)| (c.as_slice(), *t)));
        let ref_text = req
            .voice_clone
            .as_ref()
            .and_then(|v| v.ref_text.as_deref())
            .unwrap_or("");

        if let Some(spk) = ref_spk_emb {
            if spk.len() != self.talker.hidden_size {
                bail!(
                    "ref_spk_emb dim {} != talker hidden {}",
                    spk.len(),
                    self.talker.hidden_size
                );
            }
        }

        let t_build = Instant::now();
        let prompt = build_prompt(
            &mut self.rt,
            &self.talker_tables,
            &mut self.talker,
            &self.code_predictor.codec_embds,
            &self.tok,
            &req.text,
            &req.lang,
            req.instruct.as_deref().unwrap_or(""),
            req.speaker.as_deref().unwrap_or(""),
            ref_spk_emb,
            ref_text,
            ref_codes,
        )?;
        stats.prompt_build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        let t_prefill = Instant::now();
        self.talker
            .prefill_device(&mut self.rt, &prompt.input_embed, prompt.t_ctx)?;
        stats.prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let sp = &req.sampling;
        let talker_temp = if sp.do_sample { sp.temperature } else { 0.0 };
        let subtk_temp = if sp.subtalker_do_sample {
            sp.subtalker_temperature
        } else {
            0.0
        };
        let vocab = self.talker.vocab_size;
        let eos_id = self.talker.codec_specials.eos_id;

        self.talker.prepare_decode_utterance(
            &self.rt,
            &prompt.trailing_text_hidden,
            prompt.t_trailing,
            &prompt.tts_pad_embed,
        )?;
        self.code_predictor.prepare_utterance(
            &self.rt,
            sp.seed,
            talker_temp,
            sp.top_k,
            sp.top_p,
            sp.repetition_penalty,
            subtk_temp,
            sp.subtalker_top_k,
            sp.subtalker_top_p,
            vocab,
        )?;

        let mut pending_frames: Vec<[i32; 16]> = Vec::with_capacity(chunk_frames);
        let mut codec_primed = false;
        let mut cancelled = false;
        let mut total_samples = 0usize;

        for step in 0..sp.max_new_tokens {
            let t_cp = Instant::now();
            let codes = self.code_predictor.sample_c0_and_predict_frame(
                &mut self.rt,
                &self.talker.d_logits,
                &self.talker.hidden_bridge,
                &self.talker.d_step,
                &self.talker.codec_embd,
                vocab,
                eos_id,
            )?;
            stats.code_predictor_ms += t_cp.elapsed().as_secs_f64() * 1000.0;

            if codes[0] == eos_id {
                break;
            }

            let need_next_talker = step + 1 < sp.max_new_tokens;
            let flush_now = pending_frames.len() + 1 >= chunk_frames;

            // Queue next Talker step immediately when not flushing audio so GPU stays overlapped;
            // when flushing audio, run CodecDecoder after queuing Talker so stream stays pipelined.
            if need_next_talker && !flush_now {
                let t_tk = Instant::now();
                self.talker.launch_decode_step_async(
                    &mut self.rt,
                    &self.code_predictor.d_codes,
                    &self.code_predictor.codec_embds,
                )?;
                stats.talker_decode_ms += t_tk.elapsed().as_secs_f64() * 1000.0;
            }

            pending_frames.push(codes);
            stats.n_frames += 1;

            if flush_now {
                let t_codec = Instant::now();
                if !codec_primed {
                    self.codec_decoder.begin_stream(&mut self.rt, ref_codes)?;
                    codec_primed = true;
                }
                let pcm = self
                    .codec_decoder
                    .decode_stream_frames(&mut self.rt, &pending_frames)?;
                stats.codec_decode_ms += t_codec.elapsed().as_secs_f64() * 1000.0;
                total_samples += pcm.len();
                pending_frames.clear();
                if !on_chunk(&pcm)? {
                    cancelled = true;
                    break;
                }
                if need_next_talker {
                    let t_tk = Instant::now();
                    self.talker.launch_decode_step_async(
                        &mut self.rt,
                        &self.code_predictor.d_codes,
                        &self.code_predictor.codec_embds,
                    )?;
                    stats.talker_decode_ms += t_tk.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }

        if !cancelled && !pending_frames.is_empty() {
            let t_codec = Instant::now();
            if !codec_primed {
                self.codec_decoder.begin_stream(&mut self.rt, ref_codes)?;
            }
            let pcm = self
                .codec_decoder
                .decode_stream_frames(&mut self.rt, &pending_frames)?;
            stats.codec_decode_ms += t_codec.elapsed().as_secs_f64() * 1000.0;
            total_samples += pcm.len();
            let _ = on_chunk(&pcm)?;
        }

        stats.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        stats.audio_sec = (total_samples as f64) / (TOKENIZER_SAMPLE_RATE as f64);
        stats.rtf = if stats.audio_sec > 0.0 {
            (stats.total_ms / 1000.0) / stats.audio_sec
        } else {
            0.0
        };
        Ok(stats)
    }

    /// Extract speaker embedding and RVQ codes from a WAV file using the engine's existing CUDA runtime.
    /// Drops `SpeakerEncoder` before loading `CodecEncoder` to keep peak VRAM minimal.
    pub fn extract_voice_ref_files(
        &mut self,
        talker_model: &Path,
        codec_model: &Path,
        audio_path: &Path,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<(Vec<f32>, Vec<i32>, usize, f64)> {
        extract_voice_ref_with_rt(&mut self.rt, talker_model, codec_model, audio_path, on_phase)
    }
}

fn extract_voice_ref_with_rt(
    rt: &mut CudaRuntime,
    talker_model: &Path,
    codec_model: &Path,
    audio_path: &Path,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(Vec<f32>, Vec<i32>, usize, f64)> {
    on_phase("LOADING WAV");
    let audio_24k = crate::audio::load_wav_24k_mono(audio_path)?;
    if audio_24k.len() < 1920 {
        bail!(
            "reference audio is too short ({} samples @ 24kHz, need at least 1920)",
            audio_24k.len()
        );
    }
    let audio_sec = audio_24k.len() as f64 / 24_000.0;

    on_phase("SPEAKER ENCODER");
    let spk_emb = {
        let talker_gf = GgufFile::open(talker_model)?;
        let spk_enc = crate::model::speaker_encoder::SpeakerEncoder::load(rt, &talker_gf)?;
        let emb = spk_enc.extract_from_audio_24k(rt, &audio_24k)?;
        drop(spk_enc);
        drop(talker_gf);
        emb
    };

    on_phase("CODEC ENCODER");
    let (rvq_codes, rvq_frames) = {
        let codec_gf = GgufFile::open(codec_model)?;
        let codec_enc = crate::model::codec_encoder::CodecEncoder::load(rt, &codec_gf)?;
        let out = codec_enc.encode_audio_24k(rt, &audio_24k)?;
        drop(codec_enc);
        drop(codec_gf);
        out
    };

    Ok((spk_emb, rvq_codes, rvq_frames, audio_sec))
}

/// Extract speaker embedding and RVQ codes using a fresh temporary CUDA runtime.
pub fn extract_voice_ref_standalone(
    device_id: usize,
    talker_model: &Path,
    codec_model: &Path,
    audio_path: &Path,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(Vec<f32>, Vec<i32>, usize, f64)> {
    on_phase("INIT CUDA");
    let mut rt = CudaRuntime::new(device_id)?;
    extract_voice_ref_with_rt(&mut rt, talker_model, codec_model, audio_path, on_phase)
}
