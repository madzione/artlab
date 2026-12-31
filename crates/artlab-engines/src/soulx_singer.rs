//! SoulX-Singer singing voice conversion through audio.cpp (`audiocpp_cli --task svc --family soulx_singer`,
//! docs/music-studio.md#voice-conversion). Converts an isolated vocal track to match a target reference voice
//! (zero-shot, audio only) on Vulkan, with pitch shift and automatic pitch-range matching.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::process::{self, Control, Invocation};

/// audio.cpp's family name for SoulX-Singer.
pub const FAMILY: &str = "soulx_singer";
/// Native output sample rate of SoulX-Singer SVC (mono).
pub const SAMPLE_RATE: u32 = 24_000;
/// Package filenames, recommended first (Q8_0 is ~1.59 GB; DiT matrices quantized, vocoder FP16, Whisper/RMVPE FP32).
pub const PACKAGES: [&str; 2] = ["soulx-singer-svc-q8_0.gguf", "soulx-singer-svc-f16.gguf"];
/// Default Euler flow-matching denoising steps.
pub const DEFAULT_STEPS: u32 = 32;
/// Default classifier-free guidance strength (0 disables CFG).
pub const DEFAULT_GUIDANCE: f32 = 3.0;
/// Allowed semitone shift range.
pub const MIN_PITCH_SHIFT: i32 = -24;
pub const MAX_PITCH_SHIFT: i32 = 24;
/// Recommended cap for reference audio length (Whisper encoder window is 30 s).
pub const MAX_REF_SECONDS: f64 = 25.0;

/// One singing voice conversion request.
#[derive(Debug, Clone, PartialEq)]
pub struct SvcRequest {
    /// Isolated source vocals WAV.
    pub source: PathBuf,
    /// Target voice reference WAV (5–25 s clean speech or singing).
    pub voice_ref: PathBuf,
    /// Euler denoising steps (default 32).
    pub steps: u32,
    /// Classifier-free guidance scale (default 3.0; 0 disables CFG).
    pub guidance: f32,
    /// Manual pitch shift in semitones (−24..=24).
    pub pitch_shift: i32,
    /// Match source median pitch to reference when `pitch_shift == 0`.
    pub auto_pitch_shift: bool,
    /// Sampling seed.
    pub seed: u64,
}

/// SoulX-Singer SVC GGUF among `files`, the recommended Q8_0 package first.
pub fn find_model(files: &[PathBuf]) -> Option<PathBuf> {
    let package = PACKAGES.iter().find_map(|n| files.iter().find(|p| p.file_name().is_some_and(|f| f == *n)));
    let renamed = || {
        files.iter().find(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "");
            n.ends_with("gguf") && n.contains("soulx") && n.contains("singer") && n.contains("svc")
        })
    };
    package.or_else(renamed).cloned()
}

/// The command line for one SoulX-Singer SVC run: offline, Vulkan, float32 WAV output, and `--log`.
pub fn command(bin: &Path, model: &Path, req: &SvcRequest, out: &Path, threads: u32) -> Invocation {
    let pitch = req.pitch_shift.clamp(MIN_PITCH_SHIFT, MAX_PITCH_SHIFT);
    let steps = req.steps.max(1);
    let guidance = if req.guidance.is_finite() { req.guidance.max(0.0) } else { DEFAULT_GUIDANCE };
    let seed = (req.seed % (i64::MAX as u64)) as i64;
    Invocation::new(bin)
        .args(["--task", "svc", "--family", FAMILY, "--mode", "offline", "--backend", "vulkan"])
        .arg("--model")
        .arg(model)
        .arg("--threads")
        .arg(threads.max(1).to_string())
        .arg("--audio")
        .arg(&req.source)
        .arg("--voice-ref")
        .arg(&req.voice_ref)
        .arg("--request-option")
        .arg(format!("num_steps={steps}"))
        .arg("--request-option")
        .arg(format!("guidance_scale={guidance}"))
        .arg("--request-option")
        .arg(format!("pitch_shift={pitch}"))
        .arg("--request-option")
        .arg(format!("auto_pitch_shift={}", req.auto_pitch_shift))
        .arg("--request-option")
        .arg(format!("seed={seed}"))
        .args(["--out-format", "float32"])
        .arg("--out")
        .arg(out)
        .arg("--log")
}

/// What a SoulX-Singer log line says.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    Finished,
    Failed(String),
}

pub fn parse_line(line: &str) -> Option<Line> {
    let t = line.trim();
    if let Some(msg) = t.strip_prefix("audiocpp_cli failed:") {
        return Some(Line::Failed(msg.trim().to_string()));
    }
    let (_, rest) = t.split_once("] ").unwrap_or(("", t));
    if rest.starts_with("session.wall_ms ") {
        return Some(Line::Finished);
    }
    None
}

/// Initial time estimate in seconds: ~3.5 s model load + ~0.45 s per second of vocals at 32 steps, scaling with steps.
pub fn estimate_seconds(seconds: f64, steps: u32) -> f64 {
    let k = steps.max(1) as f64 / DEFAULT_STEPS as f64;
    3.5 + seconds.max(1.0) * 0.45 * (0.25 + 0.75 * k)
}

/// Run SoulX-Singer SVC on `req.source` with target `req.voice_ref`, writing the 24 kHz mono WAV to `out`.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    bin: &Path,
    model: &Path,
    req: &SvcRequest,
    out: &Path,
    threads: u32,
    total_guess: f64,
    log: &Path,
    on: &mut (dyn FnMut(Progress) + Send),
    cancel: &CancellationToken,
) -> Result<()> {
    if !bin.is_file() {
        bail!("audio.cpp not found at {}. {}", bin.display(), crate::catalog::ENGINES_GONE);
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let inv = command(bin, model, req, out, threads);
    let finished = Arc::new(AtomicBool::new(false));
    let failed: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
    let started = Instant::now();
    let total = total_guess.max(2.0);
    let (fin, fl) = (finished.clone(), failed.clone());
    let proc = process::run(&inv, log, cancel, move |l| {
        match parse_line(l) {
            Some(Line::Finished) => fin.store(true, Ordering::Relaxed),
            Some(Line::Failed(m)) => *fl.lock().unwrap() = Some(m),
            None => {}
        }
        Control::Continue
    });
    tokio::pin!(proc);
    let mut tick = tokio::time::interval(Duration::from_millis(400));
    let outcome = loop {
        tokio::select! {
            o = &mut proc => break o?,
            _ = tick.tick() => {
                let elapsed = started.elapsed().as_secs_f64();
                let phase = if finished.load(Ordering::Relaxed) {
                    "Writing vocals"
                } else if elapsed < 3.0 {
                    "Loading SoulX-Singer"
                } else {
                    "Converting vocals"
                };
                let fraction = if finished.load(Ordering::Relaxed) { 0.98 } else { (elapsed / total).min(0.96) as f32 };
                on(Progress { phase: phase.into(), fraction: Some(fraction), eta_secs: Some((total - elapsed).max(1.0) as f32) });
            }
        }
    };
    if !outcome.success() || !out.is_file() {
        let why = failed.lock().unwrap().take().or(outcome.last_line).unwrap_or_else(|| "no reason given".into());
        bail!("SoulX-Singer SVC stopped: {why} (log: {})", log.display());
    }
    let secs = artlab_core::sound::seconds_of(out).with_context(|| format!("{} isn't a WAV file", out.display()))?;
    if secs <= 0.0 {
        bail!("SoulX-Singer SVC wrote an empty file");
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_and_log_parsing() {
        let req = SvcRequest {
            source: "/w/vocals.wav".into(),
            voice_ref: "/w/ref.wav".into(),
            steps: 32,
            guidance: 3.0,
            pitch_shift: 30,
            auto_pitch_shift: true,
            seed: 2026,
        };
        let inv = command(Path::new("/usr/bin/audiocpp_cli"), Path::new("/m/soulx-singer-svc-q8_0.gguf"), &req, Path::new("/w/out.wav"), 8);
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let has = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(has("--task", "svc") && has("--family", "soulx_singer") && has("--backend", "vulkan"));
        assert!(has("--model", "/m/soulx-singer-svc-q8_0.gguf") && has("--threads", "8"));
        assert!(has("--audio", "/w/vocals.wav") && has("--voice-ref", "/w/ref.wav"));
        assert!(has("--request-option", "num_steps=32") && has("--request-option", "guidance_scale=3"));
        assert!(has("--request-option", "pitch_shift=24"), "clamped to MAX_PITCH_SHIFT: {args:?}");
        assert!(has("--request-option", "auto_pitch_shift=true") && has("--request-option", "seed=2026"));
        assert!(has("--out-format", "float32") && has("--out", "/w/out.wav") && args.contains(&"--log".to_string()));

        assert_eq!(parse_line("[TIMING ts=1] session.wall_ms 14231.5"), Some(Line::Finished));
        assert_eq!(parse_line("audiocpp_cli failed: no voiced segments"), Some(Line::Failed("no voiced segments".into())));
        assert_eq!(parse_line("ggml_vulkan: Found 1 Vulkan devices:"), None);
    }

    #[test]
    fn finds_svc_model_only() {
        assert!(find_model(&["/m/soulx-singer-q8_0.gguf".into()]).is_none(), "SVS checkpoint is not SVC");
        let q8 = PathBuf::from("/m/soulx-singer-svc-q8_0.gguf");
        let f16 = PathBuf::from("/m/soulx-singer-svc-f16.gguf");
        let renamed = PathBuf::from("/m/SoulX_Singer_SVC_custom.gguf");
        assert_eq!(find_model(&[renamed.clone(), f16.clone(), q8.clone()]), Some(q8));
        assert_eq!(find_model(&[renamed.clone(), f16.clone()]), Some(f16));
        assert_eq!(find_model(std::slice::from_ref(&renamed)), Some(renamed));
        assert!(estimate_seconds(60.0, 32) > estimate_seconds(60.0, 16));
    }
}
