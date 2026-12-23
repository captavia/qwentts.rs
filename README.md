# qwentts-rs

Pure Rust + `cudarc` + custom `nvcc` PTX CUDA implementation of **Qwen3-TTS 12 Hz**.

A single native binary under 10 MB that dynamically loads **only the NVIDIA driver** (`libcuda.so` / `nvcuda.dll`) with no extra runtime dependencies.

## Highlights

- **Zero heavy runtime dependencies**: Pure-PTX WMMA FP16 Tensor Core GEMM replaces cuBLAS; built-in WAV I/O, resampling, STFT, and BPE tokenizer.
- **Custom CUDA kernels**:
  - Repacked **Q8_0 SoA dp4a GEMV** with fused QKV, SwiGLU+quantize, and RMSNorm+quantize kernels.
  - **CUDA Graphs** for both Talker and CodePredictor decode loops.
  - **FlashDecoding Split-K GQA** attention for low-latency autoregressive decoding.
  - **Dual-PTX WMMA GEMM** (`compute_75` synchronous fallback + `compute_80` double-buffered `cp.async`), automatically selected at runtime.
  - Persistent causal **streaming 12 Hz codec decoder** with ICL reference state caching.
- **Four built-in frontends** in one binary:
  - `synth` — CLI synthesis to 24 kHz mono PCM16 WAV.
  - `add-ref` — GPU speaker embedding & RVQ voice preset extraction (`.spk` / `.rvq` / `.txt`).
  - `serve` — OpenAI-compatible HTTP/1.1 TTS server with chunked low-latency audio streaming.
  - `tui` — Interactive terminal UI with mouse support, live memory/VRAM monitoring, sampling controls, and audio playback.

## Hardware & Runtime Requirements

- **Supported GPUs**:
  - **GeForce GTX 16 / RTX 20 series** (Turing)
  - **GeForce RTX 30 / 40 / 50 series** (Ampere / Ada Lovelace / Blackwell)
  - **NVIDIA Jetson Orin** (tested on Jetson Orin Nano)
  - *Technically requires CUDA Compute Capability ≥ 7.5.*
- **Not supported**: GTX 10 series (Pascal), GTX 900 series (Maxwell), Jetson Xavier (Volta) and older GPUs, or non-NVIDIA GPUs (AMD / Intel / Apple Silicon).
- **Driver**: Standard NVIDIA driver installed on the host. No CUDA Toolkit is required at runtime.
- **Platforms** (built via GitHub Actions): Linux `x86_64`, Linux `ARM64` (Jetson / SBSA), Windows `x86_64`.

> Set `QWENTTS_FORCE_SM75=1` to force the Turing (`compute_75`) GEMM PTX kernel on newer GPUs (useful for parity testing).

## Measured Performance

Benchmarked with **Q8_0** weights (`qwen-talker-0.6b-base-Q8_0.gguf` + `qwen-tokenizer-12hz-Q8_0.gguf`):

| Device | OS / Specs | Long-Utterance RTF | Streaming TTFA | Memory Footprint |
| :--- | :--- | :---: | :---: | :--- |
| **RTX 4070 12 GB** (`sm_89`) | Windows, Ryzen 5 5600, 64 GB DDR4 | **0.08–0.09** (~11–12× RT) | — | ~1.4 GB startup VRAM (+~300 MB peak) |
| **Jetson Orin Nano** (`sm_87`) | Linux ARM64, 8 GB unified memory | **0.51–0.54** (~1.9× RT) | **~335 ms** (`chunk_frames=8`) | ~730–860 MiB net |

## Models

`qwentts-rs` loads Qwen3-TTS GGUF models (two files):

1. **Talker model** — e.g. `qwen-talker-0.6b-base-Q8_0.gguf` (supports **Base** zero-shot ICL voice cloning, **CustomVoice** via `--speaker`, and **VoiceDesign** via `--instruct`).
2. **12 Hz Codec model** — e.g. `qwen-tokenizer-12hz-Q8_0.gguf`.

## Quick Start

### 1. Extract a Voice Preset (`add-ref`)

Creates `<ref-dir>/<name>.{spk,rvq,txt}` (defaults to `./ref`). Only `.wav` files are accepted (no automatic format conversion).

```bash
qwentts-rs add-ref \
  -m qwen-talker-0.6b-base-Q8_0.gguf \
  -c qwen-tokenizer-12hz-Q8_0.gguf \
  -n vertin \
  -a reference.wav \
  -t "Exact transcript of the reference audio."
```

You can also pass `--text-file transcript.txt`, `--ref-dir ./ref`, and `--device 0`.

### 2. CLI Synthesis (`synth`)

Synthesize using a saved preset from `--ref-dir`:

```bash
qwentts-rs synth \
  -m qwen-talker-0.6b-base-Q8_0.gguf \
  -c qwen-tokenizer-12hz-Q8_0.gguf \
  --ref vertin \
  --text "Hello from qwentts-rs." \
  -o output.wav
```

Or read text from `stdin` and customize decoding/sampling:

```bash
echo "你好，这是一段本地语音合成测试。" | qwentts-rs synth \
  -m qwen-talker-0.6b-base-Q8_0.gguf \
  -c qwen-tokenizer-12hz-Q8_0.gguf \
  --ref vertin \
  --lang Chinese \
  --temp 0.9 --top-k 50 --top-p 1.0 --rep-pen 1.05 \
  --seed 42 --max-new 2048 \
  -o output.wav
```

### 3. OpenAI-Compatible HTTP Server (`serve`)

```bash
qwentts-rs serve \
  -m qwen-talker-0.6b-base-Q8_0.gguf \
  -c qwen-tokenizer-12hz-Q8_0.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  --ref-dir ./ref \
  --default-voice vertin \
  --stream-chunk-frames 8
```

#### Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` / `HEAD` | `/` or `/health` | Health status, model metadata, device name, sample rate, voice count, `busy`, `queue_depth` |
| `GET` | `/v1/models` | OpenAI model list (loaded model ID plus `qwen3-tts`, `tts-1`, `tts-1-hd`) |
| `GET` | `/v1/models/:id` | Single model object (`404` if unknown) |
| `GET` | `/v1/voices` (alias `/v1/audio/voices`) | Live list of presets in `--ref-dir` and built-in speakers |
| `POST` | `/v1/audio/speech` | Synthesize speech (`wav` or `pcm`, non-streaming or chunked streaming) |

`OPTIONS` preflight requests return `204 No Content` with CORS headers. All errors follow OpenAI's JSON format: `{"error": {"message", "type", "param", "code"}}`.

#### `POST /v1/audio/speech` Examples

Non-streaming WAV:

```bash
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "Hello from the OpenAI-compatible TTS server.",
    "voice": "vertin",
    "response_format": "wav",
    "seed": 42
  }' \
  --output out.wav
```

Low-latency chunked streaming PCM (`stream: true` or `stream_format: "audio"`):

```bash
curl -N -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "Streaming audio reduces time to first audio.",
    "voice": "alloy",
    "response_format": "pcm",
    "stream": true,
    "chunk_frames": 8
  }' \
  --output out.pcm
```

Notes:
- **Supported formats**: `wav` (24 kHz mono PCM16; uses `0xFFFFFFFF` RIFF/data length when streaming) and `pcm` (raw 24 kHz mono signed 16-bit LE).
- **Voice resolution**: matches presets in `--ref-dir` (rescanned live without restart), then built-in speakers (case-insensitive). Standard OpenAI voice aliases (`alloy`, `echo`, `fable`, `nova`, `onyx`, `shimmer`, etc.) fall back to `--default-voice`, the first built-in speaker, or the first preset in `--ref-dir`.
- **Optional extension fields**: `language` (`lang`), `instructions` (`instruct`), `temperature`, `top_k`, `top_p`, `repetition_penalty` (`rep_pen`), `max_tokens` (`max_new_tokens` / `max_frames`), `seed`, `do_sample`, `greedy`, `chunk_frames` (`1..=64`), `speed` (`0.25..=4.0`, validated).
- **Response headers**: `X-Sample-Rate`, `X-Audio-Duration`, `X-Gen-Time-Ms`, `X-RTF`, `X-Frames` (non-streaming), and `X-TTFA-Ms` (streaming).
- **Streaming parity**: identical seed and parameters produce bit-exact identical PCM16 bytes between streaming and non-streaming modes. Client disconnects abort generation early.

### 4. Interactive Terminal UI (`tui`)

```bash
qwentts-rs tui \
  -m qwen-talker-0.6b-base-Q8_0.gguf \
  -c qwen-tokenizer-12hz-Q8_0.gguf \
  --ref-dir ./ref \
  --out-dir ./out
```

Keybindings (mouse click and scroll are also supported):

| Key | Action |
| :--- | :--- |
| `1` / `2` / `3` / Click | Switch tabs: `Overview` / `History` / `Device` |
| `I` | Open text input modal (UTF-8 cursor editing, `←`/`→`/`Home`/`End`/`Del`/`Ctrl+U`/`Ctrl+W`/`Ctrl+K`, `↑` recall last prompt) |
| `↑` `↓` / `j` `k` / Click | Select voice (`Overview`), history entry (`History`), or sampling parameter (`Device`) |
| `Enter` | Confirm active voice (`Overview`) or toggle Sample / Greedy (`Device`) |
| `←` `→` / `h` `l` / `-` `+` | Adjust sampling parameter on `Device` tab (or click `[-]` / `[+]`) |
| `X` | Reset sampling config to model defaults (`Device` tab) |
| `P` | Play selected WAV in `History` tab (single-instance; kills previous playback) |
| `Space` / `S` | Stop active audio playback |
| `R` | Rescan `--ref-dir` for voice presets |
| `?` / `Esc` | Toggle or close help overlay |
| `Q` | Quit |

## Building from Source

### Prerequisites

- **Rust** stable toolchain (`cargo`).
- **CUDA Toolkit** (`nvcc` + CUDA headers, compile-time only). On Windows, also install MSVC x64 Build Tools.

### Build & Test

```bash
cargo build --release
cargo test --release
```

### Build Environment Variables

| Variable | Description |
| :--- | :--- |
| `NVCC` | Explicit path to `nvcc` / `nvcc.exe` |
| `CUDA_PATH` / `CUDA_HOME` | CUDA Toolkit root directory used to locate `nvcc` |
| `CUDA_ARCH` | Override target arch for base kernels (default: `compute_75`) |
| `CUDA_ARCH_SM80` | Override target arch for `cp.async` WMMA GEMM PTX (default: `compute_80`) |

## Project Structure

```text
qwen-tts-rs/
├── build.rs                 # Cross-platform nvcc discovery & dual-PTX compilation
├── kernels/
│   ├── common.cuh           # Shared CUDA helpers
│   ├── q8_gemv.cu           # Q8_0 SoA dp4a GEMV & fused norm/QKV/SwiGLU kernels
│   ├── gemm_f16.cu          # Pure-PTX WMMA FP16->F32 GEMM (sm_75 + sm_80+)
│   ├── transformer_ops.cu   # RMSNorm, RoPE, FlashDecoding GQA, sampling
│   └── codec_ops.cu         # Causal Conv1d/TransConv1d, SnakeBeta, ConvNeXt ops
└── src/
    ├── cuda/                # CUDA driver wrapper, PTX loader, op launchers
    ├── model/               # talker, code_predictor, codec_decoder, codec_encoder, speaker_encoder
    ├── pipeline.rs          # TtsEngine (full & incremental streaming synthesis)
    ├── cli.rs               # `synth` and `add-ref` subcommands
    ├── server.rs            # OpenAI-compatible HTTP/1.1 streaming server (`serve`)
    ├── tui.rs               # Ratatui interactive terminal UI (`tui`)
    ├── ref_store.rs         # Voice preset directory scanning & I/O
    ├── wav.rs               # Strict WAV reader, PCM16/WAV encoder, .spk/.rvq I/O
    ├── audio.rs             # Sinc resampler & log-mel spectrogram extractor
    ├── gguf.rs              # Memory-mapped GGUF reader
    ├── bpe.rs               # Byte-pair encoding tokenizer
    ├── prompt.rs            # Qwen3-TTS prompt builder
    ├── sampling.rs          # Top-k / top-p / repetition penalty sampling
    └── philox.rs            # Deterministic Philox RNG
```

## License

Licensed under the [MIT License](LICENSE).

## Acknowledgements

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) for the model architecture and weights.
- `qwentts.cpp` for reference architecture and GGUF format compatibility.
