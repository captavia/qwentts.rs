use anyhow::{bail, Context, Result};
use hound::{SampleFormat, WavReader};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// Read a WAV file into mono f32 samples in [-1.0, 1.0] plus its sample rate.
/// Strictly rejects non-WAV inputs (no ffmpeg or format conversion).
pub fn read_wav_mono_f32(path: impl AsRef<Path>) -> Result<(Vec<f32>, u32)> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if ext.as_deref() != Some("wav") {
        bail!(
            "unsupported audio format for {}: only .wav files are supported (no automatic conversion)",
            path.display()
        );
    }
    let mut header = [0u8; 12];
    {
        let mut f = File::open(path)
            .with_context(|| format!("failed to open WAV file {}", path.display()))?;
        f.read_exact(&mut header).with_context(|| {
            format!(
                "invalid or truncated WAV file {} (expected RIFF/WAVE header)",
                path.display()
            )
        })?;
    }
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        bail!(
            "invalid WAV header in {}: only standard RIFF/WAVE files are supported",
            path.display()
        );
    }

    let mut reader = WavReader::open(path)
        .with_context(|| format!("failed to parse WAV file {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        bail!("WAV file {} has 0 channels", path.display());
    }
    let sample_rate = spec.sample_rate;
    if sample_rate == 0 {
        bail!("WAV file {} has invalid sample rate 0", path.display());
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("failed reading f32 samples from {}", path.display()))?,
        (SampleFormat::Int, bits) if bits > 0 && bits <= 32 => {
            let max_amp = (1u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32) / max_amp))
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("failed reading i{bits} samples from {}", path.display()))?
        }
        (fmt, bits) => {
            bail!(
                "unsupported WAV sample format ({fmt:?}, {bits}-bit) in {}",
                path.display()
            );
        }
    };

    if interleaved.is_empty() {
        bail!("WAV file {} contains no audio samples", path.display());
    }

    let frames = interleaved.len() / channels;
    let mono = if channels == 1 {
        interleaved
    } else {
        let inv = 1.0 / (channels as f32);
        let mut out = Vec::with_capacity(frames);
        for chunk in interleaved.chunks_exact(channels) {
            let sum: f32 = chunk.iter().copied().sum();
            out.push(sum * inv);
        }
        out
    };
    Ok((mono, sample_rate))
}

/// Write raw little-endian f32 speaker embedding file (.spk).
pub fn write_spk_file(path: impl AsRef<Path>, emb: &[f32]) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)
        .with_context(|| format!("failed to create .spk file {}", path.display()))?;
    let mut w = BufWriter::new(file);
    for &v in emb {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

/// Pack RVQ codes LSB-first at `code_bits` per code (no header).
pub fn pack_rvq_codes(codes: &[i32], code_bits: usize) -> Vec<u8> {
    let mask = (1u64 << code_bits) - 1;
    let total_bits = codes.len() * code_bits;
    let mut out = vec![0u8; (total_bits + 7) / 8];
    let mut acc = 0u64;
    let mut bits_in_acc = 0usize;
    let mut out_pos = 0usize;
    for &code in codes {
        acc |= ((code as u32 as u64) & mask) << bits_in_acc;
        bits_in_acc += code_bits;
        while bits_in_acc >= 8 {
            out[out_pos] = (acc & 0xFF) as u8;
            out_pos += 1;
            acc >>= 8;
            bits_in_acc -= 8;
        }
    }
    if bits_in_acc > 0 {
        out[out_pos] = (acc & 0xFF) as u8;
    }
    out
}

/// Write LSB-first packed RVQ code file (.rvq), [K, T] row-major, no header.
pub fn write_rvq_file(path: impl AsRef<Path>, codes: &[i32], code_bits: usize) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let packed = pack_rvq_codes(codes, code_bits);
    std::fs::write(path, &packed)
        .with_context(|| format!("failed to write .rvq file {}", path.display()))?;
    Ok(())
}

/// Build a standard 44-byte mono 16-bit PCM RIFF/WAVE header.
pub fn wav_pcm16_header(sample_rate: u32, data_bytes: u32) -> [u8; 44] {
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * (channels as u32) * ((bits_per_sample / 8) as u32);
    let block_align: u16 = channels * (bits_per_sample / 8);
    let riff_size: u32 = if data_bytes == u32::MAX {
        u32::MAX
    } else {
        36u32.saturating_add(data_bytes)
    };

    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&channels.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&block_align.to_le_bytes());
    hdr[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    hdr
}

/// Build a 44-byte mono 16-bit PCM RIFF/WAVE header for unspecified-length streaming.
pub fn wav_pcm16_streaming_header(sample_rate: u32) -> [u8; 44] {
    wav_pcm16_header(sample_rate, u32::MAX)
}

/// Clamp f32 samples to [-1.0, 1.0] and append little-endian signed 16-bit PCM bytes.
pub fn append_pcm16_le_bytes(out: &mut Vec<u8>, samples: &[f32]) {
    out.reserve(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
}

/// Convert f32 samples to little-endian signed 16-bit PCM bytes.
pub fn pcm16_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    append_pcm16_le_bytes(&mut out, samples);
    out
}

/// Encode mono f32 samples as a complete in-memory 16-bit PCM WAV file.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes: u32 = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(&wav_pcm16_header(sample_rate, data_bytes));
    append_pcm16_le_bytes(&mut out, samples);
    out
}

/// Write 16-bit signed PCM mono WAV file.
pub fn write_wav_pcm16(path: impl AsRef<Path>, samples: &[f32], sample_rate: u32) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)
        .with_context(|| format!("failed to create WAV file {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let data_bytes: u32 = (samples.len() * 2) as u32;
    w.write_all(&wav_pcm16_header(sample_rate, data_bytes))?;

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

/// Read raw little-endian f32 speaker embedding file (.spk).
pub fn read_spk_file(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let mut buf = Vec::new();
    File::open(path)
        .with_context(|| format!("failed to open .spk file {}", path.display()))?
        .read_to_end(&mut buf)?;
    if buf.is_empty() || buf.len() % 4 != 0 {
        bail!("invalid .spk file size ({} bytes) at {}", buf.len(), path.display());
    }
    let out: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(out)
}

/// Read LSB-first packed RVQ code file (.rvq), [K, T] row-major, no header.
pub fn read_rvq_file(
    path: impl AsRef<Path>,
    num_codebooks: usize,
    code_bits: usize,
) -> Result<(Vec<i32>, usize)> {
    let path = path.as_ref();
    let mut buf = Vec::new();
    File::open(path)
        .with_context(|| format!("failed to open .rvq file {}", path.display()))?
        .read_to_end(&mut buf)?;
    if buf.is_empty() {
        bail!("empty .rvq file: {}", path.display());
    }
    let total_bits = buf.len() * 8;
    let n_codes = total_bits / code_bits;
    if n_codes == 0 || n_codes % num_codebooks != 0 {
        bail!(
            ".rvq file {} yields {n_codes} codes, not a multiple of K={num_codebooks}",
            path.display()
        );
    }
    let mask = (1u64 << code_bits) - 1;
    let mut codes = Vec::with_capacity(n_codes);
    let mut acc = 0u64;
    let mut bits_in_acc = 0usize;
    let mut in_pos = 0usize;
    for _ in 0..n_codes {
        while bits_in_acc < code_bits && in_pos < buf.len() {
            acc |= (buf[in_pos] as u64) << bits_in_acc;
            in_pos += 1;
            bits_in_acc += 8;
        }
        codes.push((acc & mask) as i32);
        acc >>= code_bits;
        bits_in_acc -= code_bits;
    }
    let t_frames = n_codes / num_codebooks;
    Ok((codes, t_frames))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn rvq_pack_unpack_roundtrip() {
        let codes: Vec<i32> = (0..16 * 7).map(|i| ((i * 193) % 2048) as i32).collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("qwentts_rs_rvq_test_{nanos}.rvq"));
        write_rvq_file(&path, &codes, 11).unwrap();
        let (decoded, t_frames) = read_rvq_file(&path, 16, 11).unwrap();
        assert_eq!(t_frames, 7);
        assert_eq!(decoded, codes);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reject_non_wav_audio() {
        let err = read_wav_mono_f32("/tmp/sample.mp3").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("only .wav"), "unexpected error: {msg}");

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fake_wav = std::env::temp_dir().join(format!("qwentts_rs_fake_{nanos}.wav"));
        std::fs::write(&fake_wav, b"NOT_A_RIFF_FILE_123456").unwrap();
        let err2 = read_wav_mono_f32(&fake_wav).unwrap_err();
        assert!(
            err2.to_string().contains("invalid WAV header"),
            "unexpected error: {}",
            err2
        );
        let _ = std::fs::remove_file(&fake_wav);
    }

    #[test]
    fn wav_header_and_in_memory_roundtrip() {
        let samples = vec![-1.5f32, -0.5, 0.0, 0.5, 1.5];
        let wav = encode_wav_pcm16(&samples, 24_000);
        assert_eq!(wav.len(), 44 + samples.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]), 36 + 10);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 10);

        let stream_hdr = wav_pcm16_streaming_header(24_000);
        assert_eq!(stream_hdr.len(), 44);
        assert_eq!(&stream_hdr[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([stream_hdr[4], stream_hdr[5], stream_hdr[6], stream_hdr[7]]),
            u32::MAX
        );
        assert_eq!(
            u32::from_le_bytes([stream_hdr[40], stream_hdr[41], stream_hdr[42], stream_hdr[43]]),
            u32::MAX
        );

        let mut reader = WavReader::new(std::io::Cursor::new(&wav)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 24_000);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, SampleFormat::Int);
        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded, vec![-32767, -16384, 0, 16384, 32767]);
        assert_eq!(&wav[44..], &pcm16_le_bytes(&samples)[..]);
    }
}
