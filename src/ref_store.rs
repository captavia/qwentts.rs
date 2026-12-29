use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use crate::wav::{read_rvq_file, read_spk_file, write_rvq_file, write_spk_file};

pub const DEFAULT_REF_DIR: &str = "./ref";
pub const RVQ_NUM_CODEBOOKS: usize = 16;
pub const RVQ_CODE_BITS: usize = 11;

#[derive(Debug, Clone)]
pub struct VoicePreset {
    pub name: String,
    pub spk_path: PathBuf,
    pub rvq_path: PathBuf,
    pub txt_path: PathBuf,
    pub text: String,
    pub frames: usize,
}

/// Reject names that could escape the ref directory or be empty.
pub fn validate_voice_name(name: &str) -> Result<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("voice name cannot be empty");
    }
    if trimmed != name {
        bail!("voice name '{name}' must not have leading/trailing whitespace");
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') || name.contains("..") {
        bail!("invalid voice name '{name}': path separators and '..' are not allowed");
    }
    if name == "." {
        bail!("invalid voice name '{name}'");
    }
    Ok(())
}

/// Scan a reference directory for complete voice presets (`<name>.{spk,rvq,txt}`).
pub fn scan_ref_dir(ref_dir: impl AsRef<Path>) -> Result<Vec<VoicePreset>> {
    let dir = ref_dir.as_ref();
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut presets = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed to read ref directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("spk") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let rvq_path = dir.join(format!("{stem}.rvq"));
        let txt_path = dir.join(format!("{stem}.txt"));
        if !rvq_path.is_file() || !txt_path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&txt_path)
            .with_context(|| format!("failed to read {}", txt_path.display()))?
            .trim()
            .to_string();
        let rvq_bytes = std::fs::metadata(&rvq_path)?.len() as usize;
        let frames = (rvq_bytes * 8) / (RVQ_NUM_CODEBOOKS * RVQ_CODE_BITS);
        presets.push(VoicePreset {
            name: stem.to_string(),
            spk_path: path,
            rvq_path,
            txt_path,
            text,
            frames,
        });
    }
    presets.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(presets)
}

/// Load a voice clone reference (`spk`, `rvq_codes`, `rvq_frames`, `ref_text`) by preset name.
pub fn load_voice_clone_ref(
    ref_dir: impl AsRef<Path>,
    name: &str,
) -> Result<(Vec<f32>, Vec<i32>, usize, String)> {
    validate_voice_name(name)?;
    let dir = ref_dir.as_ref();
    let spk_path = dir.join(format!("{name}.spk"));
    let rvq_path = dir.join(format!("{name}.rvq"));
    let txt_path = dir.join(format!("{name}.txt"));
    if !spk_path.is_file() || !rvq_path.is_file() || !txt_path.is_file() {
        bail!(
            "voice preset '{name}' incomplete or missing in {} (need {name}.spk, {name}.rvq, {name}.txt)",
            dir.display()
        );
    }
    let spk = read_spk_file(&spk_path)?;
    let (codes, frames) = read_rvq_file(&rvq_path, RVQ_NUM_CODEBOOKS, RVQ_CODE_BITS)?;
    let text = std::fs::read_to_string(&txt_path)
        .with_context(|| format!("failed to read {}", txt_path.display()))?
        .trim()
        .to_string();
    Ok((spk, codes, frames, text))
}

/// Save `<name>.spk`, `<name>.rvq`, and `<name>.txt` under `ref_dir`.
pub fn save_voice_ref(
    ref_dir: impl AsRef<Path>,
    name: &str,
    spk: &[f32],
    rvq_codes: &[i32],
    text: &str,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    validate_voice_name(name)?;
    let dir = ref_dir.as_ref();
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create ref directory {}", dir.display()))?;
    let spk_path = dir.join(format!("{name}.spk"));
    let rvq_path = dir.join(format!("{name}.rvq"));
    let txt_path = dir.join(format!("{name}.txt"));
    write_spk_file(&spk_path, spk)?;
    write_rvq_file(&rvq_path, rvq_codes, RVQ_CODE_BITS)?;
    std::fs::write(&txt_path, format!("{}\n", text.trim()))
        .with_context(|| format!("failed to write {}", txt_path.display()))?;
    Ok((spk_path, rvq_path, txt_path))
}

/// Delete `<name>.spk`, `<name>.rvq`, and `<name>.txt` from `ref_dir`.
/// Returns how many files were removed.
pub fn delete_voice_ref(ref_dir: impl AsRef<Path>, name: &str) -> Result<usize> {
    validate_voice_name(name)?;
    let dir = ref_dir.as_ref();
    let mut removed = 0usize;
    for ext in ["spk", "rvq", "txt"] {
        let path = dir.join(format!("{name}.{ext}"));
        if path.is_file() {
            std::fs::remove_file(&path)
                .with_context(|| format!("failed to delete {}", path.display()))?;
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("qwentts_rs_ref_test_{tag}_{nanos}"))
    }

    #[test]
    fn reject_invalid_names() {
        assert!(validate_voice_name("").is_err());
        assert!(validate_voice_name("a/b").is_err());
        assert!(validate_voice_name("a\\b").is_err());
        assert!(validate_voice_name("..").is_err());
        assert!(validate_voice_name("foo..bar").is_err());
        assert!(validate_voice_name(" ok").is_err());
        assert!(validate_voice_name("vertin_1").is_ok());
    }

    #[test]
    fn save_scan_load_roundtrip() {
        let dir = temp_dir("roundtrip");
        let spk: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.001).collect();
        let frames = 5usize;
        let rvq: Vec<i32> = (0..(RVQ_NUM_CODEBOOKS * frames))
            .map(|i| ((i * 37) % 2048) as i32)
            .collect();
        save_voice_ref(&dir, "demo", &spk, &rvq, "hello world").unwrap();

        let presets = scan_ref_dir(&dir).unwrap();
        assert_eq!(presets.len(), 1);
        assert_eq!(presets[0].name, "demo");
        assert_eq!(presets[0].frames, frames);
        assert_eq!(presets[0].text, "hello world");

        let (spk2, rvq2, frames2, txt2) = load_voice_clone_ref(&dir, "demo").unwrap();
        assert_eq!(spk2, spk);
        assert_eq!(rvq2, rvq);
        assert_eq!(frames2, frames);
        assert_eq!(txt2, "hello world");

        let removed = delete_voice_ref(&dir, "demo").unwrap();
        assert_eq!(removed, 3);
        assert!(scan_ref_dir(&dir).unwrap().is_empty());
        assert_eq!(delete_voice_ref(&dir, "demo").unwrap(), 0);
        assert!(delete_voice_ref(&dir, "../evil").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
