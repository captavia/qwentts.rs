use crate::config::AppConfig;
use crate::pipeline::{
    extract_voice_ref_standalone, EngineConfig, SynthesizeRequest, TtsEngine, VoiceCloneRef,
};
use crate::ref_store::{load_voice_clone_ref, save_voice_ref, validate_voice_name};
use crate::wav::{read_rvq_file, read_spk_file, write_wav_pcm16};
use anyhow::{bail, Result};
use clap::Args;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Args)]
pub struct SynthArgs {
    /// Path to talker GGUF model (falls back to config paths.model)
    #[arg(short, long)]
    pub model: Option<PathBuf>,

    /// Path to 12 Hz codec GGUF model (falls back to config paths.codec)
    #[arg(short, long)]
    pub codec: Option<PathBuf>,

    /// Text to synthesize (reads stdin if omitted and not using --decode-rvq/--decode-codes-txt)
    #[arg(short, long)]
    pub text: Option<String>,

    /// Output WAV file path
    #[arg(short, long, default_value = "output.wav")]
    pub output: PathBuf,

    /// Language name (e.g. auto, English, Chinese)
    #[arg(long, default_value = "auto")]
    pub lang: String,

    /// Built-in speaker name (CustomVoice models)
    #[arg(long)]
    pub speaker: Option<String>,

    /// Style instruction (VoiceDesign / CustomVoice models)
    #[arg(long)]
    pub instruct: Option<String>,

    /// Reference preset name loaded from --ref-dir (loads <name>.{spk,rvq,txt})
    #[arg(long = "ref")]
    pub ref_name: Option<String>,

    /// Directory containing voice presets (falls back to config paths.ref_dir)
    #[arg(long)]
    pub ref_dir: Option<PathBuf>,

    /// Reference speaker embedding (.spk) for voice cloning
    #[arg(long)]
    pub ref_spk: Option<PathBuf>,

    /// Reference RVQ codes (.rvq) for ICL voice cloning
    #[arg(long)]
    pub ref_rvq: Option<PathBuf>,

    /// Reference transcript text for ICL voice cloning
    #[arg(long)]
    pub ref_text: Option<String>,

    /// Sampling seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Use greedy decoding (temperature = 0)
    #[arg(long, default_value_t = false)]
    pub greedy: bool,

    /// Talker/subtalker temperature override
    #[arg(long)]
    pub temp: Option<f32>,

    /// Top-k override
    #[arg(long)]
    pub top_k: Option<usize>,

    /// Top-p override
    #[arg(long)]
    pub top_p: Option<f32>,

    /// Repetition penalty override
    #[arg(long)]
    pub rep_pen: Option<f32>,

    /// Max generated audio frames (12.5 Hz)
    #[arg(long)]
    pub max_new: Option<usize>,

    /// CUDA device index (falls back to config device.index)
    #[arg(long)]
    pub device: Option<usize>,

    /// Optional directory to dump intermediate tensors for parity testing
    #[arg(long)]
    pub dump: Option<PathBuf>,

    /// Debug helper: directly decode a packed .rvq file to WAV
    #[arg(long)]
    pub decode_rvq: Option<PathBuf>,

    /// Debug helper: directly decode a whitespace-separated [T, 16] codes text file to WAV
    #[arg(long)]
    pub decode_codes_txt: Option<PathBuf>,
}

pub fn run_synth(args: SynthArgs, app_cfg: &AppConfig) -> Result<()> {
    let model = args
        .model
        .or_else(|| app_cfg.paths.model.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "talker model path not specified (pass -m/--model or configure paths.model via TUI / config.toml)"
            )
        })?;
    let codec = args
        .codec
        .or_else(|| app_cfg.paths.codec.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "codec model path not specified (pass -c/--codec or configure paths.codec via TUI / config.toml)"
            )
        })?;
    let ref_dir = args
        .ref_dir
        .unwrap_or_else(|| app_cfg.paths.ref_dir.clone());
    let device = args.device.unwrap_or(app_cfg.device.index);

    let mut cfg = EngineConfig::new(&model, &codec);
    cfg.device_id = device;
    cfg.max_seq_len = app_cfg.device.max_seq_len;
    let mut engine = TtsEngine::load(cfg)?;

    if let Some(rvq_path) = args.decode_rvq {
        let (codes_kt, t_frames) = read_rvq_file(&rvq_path, engine.talker.num_code_groups, 11)?;
        let audio = engine.decode_codes_only(&codes_kt, t_frames)?;
        write_wav_pcm16(&args.output, &audio, 24_000)?;
        eprintln!(
            "[CLI] Decoded {t_frames} frames from {} -> {} ({} samples)",
            rvq_path.display(),
            args.output.display(),
            audio.len()
        );
        return Ok(());
    }

    if let Some(txt_path) = args.decode_codes_txt {
        let content = fs::read_to_string(&txt_path)?;
        let k = engine.talker.num_code_groups;
        let rows: Vec<Vec<i32>> = content
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                l.split_whitespace()
                    .map(|tok| tok.parse::<i32>().expect("invalid code int"))
                    .collect()
            })
            .collect();
        let t_frames = rows.len();
        let mut codes_kt = vec![0i32; k * t_frames];
        for (t, row) in rows.iter().enumerate() {
            if row.len() != k {
                bail!("line {t} has {} codes, expected {k}", row.len());
            }
            for g in 0..k {
                codes_kt[g * t_frames + t] = row[g];
            }
        }
        let audio = engine.decode_codes_only(&codes_kt, t_frames)?;
        write_wav_pcm16(&args.output, &audio, 24_000)?;
        eprintln!(
            "[CLI] Decoded {t_frames} frames from {} -> {} ({} samples)",
            txt_path.display(),
            args.output.display(),
            audio.len()
        );
        return Ok(());
    }

    let text = match args.text {
        Some(t) => t,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf.trim().to_string()
        }
    };
    if text.is_empty() {
        bail!("input text is empty");
    }

    let voice_clone = if let Some(ref name) = args.ref_name {
        let (spk, codes, frames, ref_txt) = load_voice_clone_ref(&ref_dir, name)?;
        Some(VoiceCloneRef {
            ref_spk_emb: spk,
            ref_codes: Some((codes, frames)),
            ref_text: Some(args.ref_text.clone().unwrap_or(ref_txt)),
        })
    } else if let Some(ref spk_path) = args.ref_spk {
        let spk = read_spk_file(spk_path)?;
        let ref_codes = if let Some(ref rvq_path) = args.ref_rvq {
            Some(read_rvq_file(rvq_path, engine.talker.num_code_groups, 11)?)
        } else {
            None
        };
        Some(VoiceCloneRef {
            ref_spk_emb: spk,
            ref_codes,
            ref_text: args.ref_text.clone(),
        })
    } else {
        None
    };

    let mut sampling = engine.default_sampling();
    sampling.seed = args.seed;
    if args.greedy {
        sampling.do_sample = false;
        sampling.temperature = 0.0;
        sampling.subtalker_do_sample = false;
        sampling.subtalker_temperature = 0.0;
    } else if let Some(t) = args.temp {
        sampling.do_sample = t > 0.0;
        sampling.temperature = t;
        sampling.subtalker_do_sample = t > 0.0;
        sampling.subtalker_temperature = t;
    }
    if let Some(k) = args.top_k {
        sampling.top_k = k;
        sampling.subtalker_top_k = k;
    }
    if let Some(p) = args.top_p {
        sampling.top_p = p;
        sampling.subtalker_top_p = p;
    }
    if let Some(rp) = args.rep_pen {
        sampling.repetition_penalty = rp;
    }
    if let Some(mn) = args.max_new {
        sampling.max_new_tokens = mn;
    }

    let req = SynthesizeRequest {
        text,
        lang: args.lang,
        speaker: args.speaker,
        instruct: args.instruct,
        voice_clone,
        sampling,
        dump_dir: args.dump,
    };

    let res = engine.synthesize(&req, None)?;
    write_wav_pcm16(&args.output, &res.samples, res.sample_rate)?;
    eprintln!(
        "[CLI] Wrote {} ({} samples, {:.2}s, RTF {:.3})",
        args.output.display(),
        res.samples.len(),
        res.stats.audio_sec,
        res.stats.rtf
    );
    Ok(())
}

#[derive(Debug, Args)]
pub struct AddRefArgs {
    /// Path to talker Base GGUF model (falls back to config paths.model)
    #[arg(short, long)]
    pub model: Option<PathBuf>,

    /// Path to 12 Hz codec GGUF model (falls back to config paths.codec)
    #[arg(short, long)]
    pub codec: Option<PathBuf>,

    /// Preset name (saved as <ref-dir>/<name>.{spk,rvq,txt})
    #[arg(short, long)]
    pub name: String,

    /// Path to reference WAV file (only .wav supported; no automatic conversion)
    #[arg(short, long)]
    pub audio: PathBuf,

    /// Reference transcript text (conflicts with --text-file)
    #[arg(short, long, conflicts_with = "text_file")]
    pub text: Option<String>,

    /// Path to UTF-8 file containing reference transcript text
    #[arg(long)]
    pub text_file: Option<PathBuf>,

    /// Output directory for voice presets (falls back to config paths.ref_dir)
    #[arg(long)]
    pub ref_dir: Option<PathBuf>,

    /// CUDA device index (falls back to config device.index)
    #[arg(long)]
    pub device: Option<usize>,
}

pub fn run_add_ref(args: AddRefArgs, app_cfg: &AppConfig) -> Result<()> {
    validate_voice_name(&args.name)?;

    let model = args
        .model
        .or_else(|| app_cfg.paths.model.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "talker model path not specified (pass -m/--model or configure paths.model via TUI / config.toml)"
            )
        })?;
    let codec = args
        .codec
        .or_else(|| app_cfg.paths.codec.clone())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "codec model path not specified (pass -c/--codec or configure paths.codec via TUI / config.toml)"
            )
        })?;
    let ref_dir = args
        .ref_dir
        .unwrap_or_else(|| app_cfg.paths.ref_dir.clone());
    let device = args.device.unwrap_or(app_cfg.device.index);

    let ref_text = match (args.text, args.text_file) {
        (Some(t), None) => t.trim().to_string(),
        (None, Some(path)) => fs::read_to_string(&path)?.trim().to_string(),
        (None, None) => bail!("either --text or --text-file is required for add-ref"),
        _ => unreachable!(),
    };
    if ref_text.is_empty() {
        bail!("reference transcript text cannot be empty");
    }

    let t0 = Instant::now();
    let (spk_emb, rvq_codes, rvq_frames, audio_sec) =
        extract_voice_ref_standalone(device, &model, &codec, &args.audio, &mut |phase| {
            eprintln!("[AddRef] {phase} ...");
        })?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (spk_path, rvq_path, txt_path) =
        save_voice_ref(&ref_dir, &args.name, &spk_emb, &rvq_codes, &ref_text)?;

    eprintln!(
        "[AddRef] Saved preset '{}' ({:.2}s audio, {} spk-dim, {} rvq frames | total={:.0}ms)",
        args.name,
        audio_sec,
        spk_emb.len(),
        rvq_frames,
        total_ms,
    );
    eprintln!("  -> {}", spk_path.display());
    eprintln!("  -> {}", rvq_path.display());
    eprintln!("  -> {}", txt_path.display());
    Ok(())
}
