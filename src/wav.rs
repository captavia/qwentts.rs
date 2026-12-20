use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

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

    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * (channels as u32) * ((bits_per_sample / 8) as u32);
    let block_align: u16 = channels * (bits_per_sample / 8);
    let data_bytes: u32 = (samples.len() * 2) as u32;
    let riff_size: u32 = 36 + data_bytes;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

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
