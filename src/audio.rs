use anyhow::{bail, Result};
use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;
use std::path::Path;

use crate::wav::read_wav_mono_f32;

const RESAMPLE_LPFW: i32 = 6;
const RESAMPLE_ROLLOFF: f64 = 0.99;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// torchaudio.functional.resample compatible Hann-windowed sinc resampler.
/// Matches `audio-resample.h` (rolloff=0.99, lowpass_filter_width=6).
pub fn resample_hann_sinc(samples: &[f32], sr_in: u32, sr_out: u32) -> Result<Vec<f32>> {
    if samples.is_empty() || sr_in == 0 || sr_out == 0 {
        bail!("invalid resample arguments: len={}, sr_in={sr_in}, sr_out={sr_out}", samples.len());
    }
    if sr_in == sr_out {
        return Ok(samples.to_vec());
    }

    let g = gcd(sr_in as usize, sr_out as usize);
    let orig = (sr_in as usize) / g;
    let newf = (sr_out as usize) / g;

    let base_int = orig.min(newf);
    let base = (base_int as f64) * RESAMPLE_ROLLOFF;
    let width = ((RESAMPLE_LPFW as f64) * (orig as f64) / base).ceil() as usize;
    let k_size = 2 * width + orig;

    let mut kernel = vec![0.0f32; newf * k_size];
    let scale = base / (orig as f64);
    let inv_o = 1.0 / (orig as f64);
    let inv_n = 1.0 / (newf as f64);
    let lpfw = RESAMPLE_LPFW as f64;

    for j in 0..newf {
        let t_off = -(j as f64) * inv_n;
        let row = &mut kernel[j * k_size..(j + 1) * k_size];
        for k in 0..k_size {
            let idx_k = ((k as isize) - (width as isize)) as f64 * inv_o;
            let t = ((t_off + idx_k) * base).clamp(-lpfw, lpfw);
            let w = (t * PI / lpfw / 2.0).cos();
            let w2 = w * w;
            let tp = t * PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            row[k] = (sinc * w2 * scale) as f32;
        }
    }

    let n_in = samples.len();
    let target = (((sr_out as f64) * (n_in as f64)) / (sr_in as f64)).ceil() as usize;
    if target == 0 {
        bail!("resampled audio length is 0");
    }

    let n_pad = n_in + 2 * width + orig;
    let mut padded = vec![0.0f32; n_pad];
    padded[width..width + n_in].copy_from_slice(samples);

    let n_per_chan = (n_pad - k_size) / orig + 1;
    let total = n_per_chan * newf;
    let out_len = target.min(total);
    let mut out = vec![0.0f32; target];

    for t_out in 0..out_len {
        let chan = t_out % newf;
        let pos = t_out / newf;
        let w = &kernel[chan * k_size..(chan + 1) * k_size];
        let x = &padded[pos * orig..pos * orig + k_size];
        let mut sum = 0.0f32;
        for k in 0..k_size {
            sum += x[k] * w[k];
        }
        out[t_out] = sum;
    }

    Ok(out)
}

/// Load a WAV file as mono f32 resampled to 24 kHz. Strictly rejects non-WAV inputs.
pub fn load_wav_24k_mono(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let (mono, sr) = read_wav_mono_f32(path)?;
    resample_hann_sinc(&mono, sr, 24_000)
}

/// Slaney mel scale (matches `librosa.filters.mel(htk=False, norm='slaney')`).
fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if hz < min_log_hz {
        (hz - f_min) / f_sp
    } else {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if mel < min_log_mel {
        f_min + f_sp * mel
    } else {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// Compute 128-bin log-mel spectrogram matching `audio-mel.h` and `speaker-encoder-extract.h`:
/// sr=24000, n_fft=1024, hop=256, n_mels=128, fmin=0, fmax=12000.
/// Reflect pad = (n_fft - hop) / 2 = 384 each side, periodic Hann window,
/// mag = sqrt(re^2 + im^2 + 1e-9), Slaney mel filterbank, ln(max(mel, 1e-5)).
/// Returns `(log_mel, t_frames)` in `[t_frames, 128]` row-major layout.
pub fn compute_log_mel_128(samples: &[f32], sample_rate: u32) -> Result<(Vec<f32>, usize)> {
    const N_FFT: usize = 1024;
    const HOP: usize = 256;
    const N_MELS: usize = 128;
    const N_FREQ: usize = N_FFT / 2 + 1;
    const PAD: usize = (N_FFT - HOP) / 2; // 384
    const FMIN: f32 = 0.0;
    const FMAX: f32 = 12000.0;

    if samples.len() < PAD + 1 {
        bail!(
            "audio too short ({} samples) for reflect pad {PAD}",
            samples.len()
        );
    }

    // Reflect pad (boundary sample not duplicated).
    let t_in = samples.len();
    let t_pad = t_in + 2 * PAD;
    let mut padded = Vec::with_capacity(t_pad);
    for i in 0..PAD {
        padded.push(samples[PAD - i]);
    }
    padded.extend_from_slice(samples);
    for i in 0..PAD {
        padded.push(samples[t_in - 2 - i]);
    }

    let t_frames = (t_pad - N_FFT) / HOP + 1;

    // Periodic Hann window.
    let hann: Vec<f64> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / (N_FFT as f64)).cos()))
        .collect();

    // Slaney mel filterbank [N_MELS, N_FREQ].
    let mmin = hz_to_mel_slaney(FMIN);
    let mmax = hz_to_mel_slaney(FMAX);
    let mel_pts: Vec<f32> = (0..N_MELS + 2)
        .map(|i| mmin + (mmax - mmin) * (i as f32) / ((N_MELS + 1) as f32))
        .collect();
    let hz_pts: Vec<f32> = mel_pts.iter().map(|&m| mel_to_hz_slaney(m)).collect();
    let fft_freqs: Vec<f32> = (0..N_FREQ)
        .map(|k| (k as f32) * (sample_rate as f32) / (N_FFT as f32))
        .collect();

    let mut mel_basis = vec![0.0f32; N_MELS * N_FREQ];
    let mut mel_nonzero: Vec<(usize, usize)> = Vec::with_capacity(N_MELS);
    for m in 0..N_MELS {
        let lo = hz_pts[m];
        let md = hz_pts[m + 1];
        let hi = hz_pts[m + 2];
        let enorm = 2.0f32 / (hi - lo);
        let mut first = N_FREQ;
        let mut last = 0usize;
        for k in 0..N_FREQ {
            let f = fft_freqs[k];
            let up = (f - lo) / (md - lo);
            let down = (hi - f) / (hi - md);
            let w = up.min(down).max(0.0) * enorm;
            if w > 0.0 {
                mel_basis[m * N_FREQ + k] = w;
                if k < first {
                    first = k;
                }
                last = k + 1;
            }
        }
        mel_nonzero.push((first, last));
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut buf = vec![Complex::new(0.0f64, 0.0f64); N_FFT];
    let mut mag = vec![0.0f32; N_FREQ];
    let mut log_mel = vec![0.0f32; t_frames * N_MELS];

    for t in 0..t_frames {
        let start = t * HOP;
        for i in 0..N_FFT {
            buf[i] = Complex::new((padded[start + i] as f64) * hann[i], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..N_FREQ {
            let re = buf[k].re as f32;
            let im = buf[k].im as f32;
            mag[k] = (re * re + im * im + 1e-9f32).sqrt();
        }
        let out_row = &mut log_mel[t * N_MELS..(t + 1) * N_MELS];
        for m in 0..N_MELS {
            let (first, last) = mel_nonzero[m];
            let row = &mel_basis[m * N_FREQ..];
            let mut sum = 0.0f32;
            for k in first..last {
                sum += row[k] * mag[k];
            }
            out_row[m] = sum.max(1e-5f32).ln();
        }
    }

    Ok((log_mel, t_frames))
}
