//! Best-effort cross-platform audio playback and host memory helper.

use anyhow::Result;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use time::{OffsetDateTime, UtcOffset};

static LOCAL_OFFSET: OnceLock<UtcOffset> = OnceLock::new();

pub(crate) fn local_offset() -> UtcOffset {
    *LOCAL_OFFSET.get_or_init(|| UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC))
}

pub(crate) fn local_hms() -> String {
    let dt = OffsetDateTime::now_utc().to_offset(local_offset());
    format!("{:02}:{:02}:{:02}", dt.hour(), dt.minute(), dt.second())
}

pub(crate) fn local_timestamp_compact() -> String {
    let dt = OffsetDateTime::now_utc().to_offset(local_offset());
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        dt.year(),
        dt.month() as u8,
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second()
    )
}

pub(crate) fn read_host_rss_bytes() -> usize {
    let Ok(s) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let pages: usize = s
        .split_whitespace()
        .nth(1)
        .and_then(|tok| tok.parse().ok())
        .unwrap_or(0);
    pages.saturating_mul(4096)
}

#[cfg(target_os = "windows")]
pub(crate) fn play_wav_best_effort(path: &PathBuf) -> Result<(Option<Child>, String)> {
    let escaped = path.display().to_string().replace('\'', "''");
    let script = format!("(New-Object Media.SoundPlayer '{escaped}').PlaySync()");
    match Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => Ok((Some(child), format!("Playing via PowerShell: {}", path.display()))),
        Err(_) => Ok((
            None,
            format!("Failed to launch PowerShell player. File: {}", path.display()),
        )),
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn play_wav_best_effort(path: &PathBuf) -> Result<(Option<Child>, String)> {
    match Command::new("afplay")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => Ok((Some(child), format!("Playing via afplay: {}", path.display()))),
        Err(_) => Ok((None, format!("afplay not available. File: {}", path.display()))),
    }
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
pub(crate) fn play_wav_best_effort(path: &PathBuf) -> Result<(Option<Child>, String)> {
    for (bin, args) in [
        ("aplay", vec!["-q"]),
        ("paplay", vec![]),
        ("pw-play", vec![]),
        ("ffplay", vec!["-nodisp", "-autoexit", "-loglevel", "quiet"]),
        ("mpv", vec!["--no-video", "--really-quiet"]),
    ] {
        if let Ok(child) = Command::new(bin)
            .args(&args)
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            return Ok((Some(child), format!("Playing via {bin}: {}", path.display())));
        }
    }
    Ok((
        None,
        format!(
            "No audio player found (aplay/paplay/pw-play/ffplay/mpv). File: {}",
            path.display()
        ),
    ))
}
