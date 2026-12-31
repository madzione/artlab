//! Qwen3-TTS 12Hz 1.7B VoiceDesign through audio.cpp (`audiocpp_cli --task vdes --family qwen3_tts`,
//! docs/music-studio.md#voice-designer). Synthesizes a custom voice sample from a natural-language voice description
//! and sample text on Vulkan, producing a 24 kHz mono WAV that can be saved as a reusable Voice and used for singing
//! voice conversion.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::process::{self, Control, Invocation};

/// audio.cpp's family name for Qwen3-TTS.
pub const FAMILY: &str = "qwen3_tts";
/// Native output sample rate of Qwen3-TTS (mono).
pub const SAMPLE_RATE: u32 = 24_000;
/// Package filenames, recommended first (Q8_0 is ~2.82 GB).
pub const PACKAGES: [&str; 2] = ["qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf", "qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf"];
/// Default sampling controls (upstream Qwen3-TTS defaults).
pub const DEFAULT_TEMPERATURE: f32 = 0.9;
pub const DEFAULT_TOP_K: u32 = 50;
pub const DEFAULT_TOP_P: f32 = 1.0;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.05;

/// The ten languages Qwen3-TTS 12Hz 1.7B VoiceDesign supports (`qwen3_tts.json`).
pub const LANGUAGES: [(&str, &str); 10] = [
    ("en", "English"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
];

pub fn language_name(code: &str) -> &str {
    LANGUAGES.iter().find(|(c, _)| *c == code).map_or(code, |(_, n)| n)
}

/// One VoiceDesign synthesis request.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceDesignRequest {
    /// Sample line to speak in the designed voice (`--text`).
    pub text: String,
    /// Natural-language description of the voice: timbre, age, gender, warmth, delivery (`--instruct`).
    pub instruct: String,
    /// Language code from [`LANGUAGES`], or `"auto"` / empty.
    pub language: String,
    /// Sampling seed (truncated to u32 as Qwen3-TTS expects).
    pub seed: u64,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    /// Optional codec token cap (12 Hz = ~12 tokens/sec; None uses checkpoint default 2048).
    pub max_tokens: Option<u32>,
}

/// Qwen3-TTS 1.7B VoiceDesign GGUF among `files`, the recommended Q8_0 package first.
pub fn find_voicedesign_model(files: &[PathBuf]) -> Option<PathBuf> {
    let package = PACKAGES.iter().find_map(|n| files.iter().find(|p| p.file_name().is_some_and(|f| f == *n)));
    let renamed = || {
        files.iter().find(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "");
            n.ends_with("gguf") && n.contains("qwen3") && n.contains("tts") && n.contains("voicedesign")
        })
    };
    package.or_else(renamed).cloned()
}

/// The command line for one Qwen3-TTS VoiceDesign run: offline, Vulkan, PCM16 WAV output, and `--log`.
pub fn command(bin: &Path, model: &Path, req: &VoiceDesignRequest, out: &Path, threads: u32) -> Invocation {
    let temp = if req.temperature.is_finite() && req.temperature > 0.0 { req.temperature } else { DEFAULT_TEMPERATURE };
    let top_p = if req.top_p.is_finite() { req.top_p.clamp(0.05, 1.0) } else { DEFAULT_TOP_P };
    let rep = if req.repetition_penalty.is_finite() && req.repetition_penalty > 0.0 {
        req.repetition_penalty
    } else {
        DEFAULT_REPETITION_PENALTY
    };
    let mut inv = Invocation::new(bin)
        .args(["--task", "vdes", "--family", FAMILY, "--mode", "offline", "--backend", "vulkan"])
        .arg("--model")
        .arg(model)
        .arg("--threads")
        .arg(threads.max(1).to_string())
        .arg("--text")
        .arg(req.text.trim())
        .args(["--do-sample", "true"])
        .arg("--temperature")
        .arg(format!("{temp:.3}"))
        .arg("--top-k")
        .arg(req.top_k.to_string())
        .arg("--top-p")
        .arg(format!("{top_p:.3}"))
        .arg("--repetition-penalty")
        .arg(format!("{rep:.3}"))
        .arg("--seed")
        .arg((req.seed as u32).to_string());
    if !req.instruct.trim().is_empty() {
        inv = inv.arg("--instruct").arg(req.instruct.trim());
    }
    let lang = req.language.trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("auto") {
        inv = inv.arg("--language").arg(lang);
    }
    if let Some(m) = req.max_tokens.filter(|&m| m > 0) {
        inv = inv.arg("--max-tokens").arg(m.to_string());
    }
    inv.args(["--out-format", "pcm16"]).arg("--out").arg(out).arg("--log")
}

/// What a Qwen3-TTS log line says.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    Prefilled,
    TalkerDone,
    Decoded,
    Failed(String),
}

pub fn parse_line(line: &str) -> Option<Line> {
    let t = line.trim();
    if let Some(msg) = t.strip_prefix("audiocpp_cli failed:") {
        return Some(Line::Failed(msg.trim().to_string()));
    }
    let (_, rest) = t.split_once("] ").unwrap_or(("", t));
    if rest.starts_with("qwen3_tts.voice_design_prefill_build_ms ") || rest.starts_with("qwen3_tts.talker.prefill_ms ") {
        return Some(Line::Prefilled);
    }
    if rest.starts_with("qwen3_tts.talker_ms ") || rest.starts_with("qwen3_tts.talker.total_ms ") {
        return Some(Line::TalkerDone);
    }
    if rest.starts_with("qwen3_tts.speech_decoder_ms ") || rest.starts_with("session.wall_ms ") {
        return Some(Line::Decoded);
    }
    None
}

/// Initial time estimate in seconds: ~3.5 s model load + ~0.045 s per character of sample text.
pub fn estimate_seconds(chars: usize) -> f64 {
    3.5 + (chars.max(20) as f64) * 0.045
}

/// Run Qwen3-TTS VoiceDesign, writing the 24 kHz mono WAV to `out`.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    bin: &Path,
    model: &Path,
    req: &VoiceDesignRequest,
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
    if req.text.trim().is_empty() {
        bail!("Voice designer needs a short sample text for the voice to speak.");
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let inv = command(bin, model, req, out, threads);
    // 0 loading, 1 generating voice tokens, 2 decoding audio, 3 writing.
    let phase = Arc::new(AtomicU8::new(0));
    let failed: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
    let started = Instant::now();
    let total = total_guess.max(2.0);
    let (ph, fl) = (phase.clone(), failed.clone());
    let proc = process::run(&inv, log, cancel, move |l| {
        match parse_line(l) {
            Some(Line::Prefilled) => ph.fetch_max(1, Ordering::Relaxed),
            Some(Line::TalkerDone) => ph.fetch_max(2, Ordering::Relaxed),
            Some(Line::Decoded) => ph.fetch_max(3, Ordering::Relaxed),
            Some(Line::Failed(m)) => {
                *fl.lock().unwrap() = Some(m);
                0
            }
            None => 0,
        };
        Control::Continue
    });
    tokio::pin!(proc);
    let mut tick = tokio::time::interval(Duration::from_millis(350));
    let outcome = loop {
        tokio::select! {
            o = &mut proc => break o?,
            _ = tick.tick() => {
                let elapsed = started.elapsed().as_secs_f64();
                let st = phase.load(Ordering::Relaxed);
                let name = match st {
                    0 if elapsed < 2.5 => "Loading Qwen3-TTS",
                    0 | 1 => "Designing voice",
                    2 => "Decoding audio",
                    _ => "Writing sample",
                };
                let frac = if st >= 3 { 0.98 } else { (elapsed / total).min(0.96) as f32 };
                on(Progress { phase: name.into(), fraction: Some(frac), eta_secs: Some((total - elapsed).max(1.0) as f32) });
            }
        }
    };
    if !outcome.success() || !out.is_file() {
        let why = failed.lock().unwrap().take().or(outcome.last_line).unwrap_or_else(|| "no reason given".into());
        bail!("Qwen3-TTS VoiceDesign stopped: {why} (log: {})", log.display());
    }
    let secs = artlab_core::sound::seconds_of(out).with_context(|| format!("{} isn't a WAV file", out.display()))?;
    if secs <= 0.0 {
        bail!("Qwen3-TTS VoiceDesign wrote an empty file");
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_and_log_parsing() {
        let req = VoiceDesignRequest {
            text: "Hello from the studio.".into(),
            instruct: "Warm husky female alto singer, clear diction".into(),
            language: "en".into(),
            seed: 42,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            max_tokens: Some(400),
        };
        let inv = command(
            Path::new("/usr/bin/audiocpp_cli"),
            Path::new("/m/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf"),
            &req,
            Path::new("/w/voice.wav"),
            8,
        );
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let has = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(has("--task", "vdes") && has("--family", "qwen3_tts") && has("--backend", "vulkan"));
        assert!(has("--model", "/m/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf") && has("--threads", "8"));
        assert!(has("--text", "Hello from the studio.") && has("--instruct", "Warm husky female alto singer, clear diction"));
        assert!(has("--language", "en") && has("--seed", "42") && has("--max-tokens", "400"));
        assert!(has("--out-format", "pcm16") && has("--out", "/w/voice.wav") && args.contains(&"--log".to_string()));

        let mut auto = req.clone();
        auto.language = "auto".into();
        auto.instruct.clear();
        auto.max_tokens = None;
        let args2: Vec<String> = command(Path::new("x"), Path::new("m"), &auto, Path::new("o"), 4)
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            !args2.contains(&"--language".to_string())
                && !args2.contains(&"--instruct".to_string())
                && !args2.contains(&"--max-tokens".to_string())
        );

        assert_eq!(parse_line("[TIMING ts=1] qwen3_tts.voice_design_prefill_build_ms 4.2"), Some(Line::Prefilled));
        assert_eq!(parse_line("[TIMING ts=1] qwen3_tts.talker_ms 1200.0"), Some(Line::TalkerDone));
        assert_eq!(parse_line("[TIMING ts=1] qwen3_tts.speech_decoder_ms 120.0"), Some(Line::Decoded));
        assert_eq!(parse_line("audiocpp_cli failed: bad model"), Some(Line::Failed("bad model".into())));
    }

    #[test]
    fn finds_voicedesign_model_only() {
        assert!(find_voicedesign_model(&["/m/qwen3-tts-12hz-1.7b-base-q8_0.gguf".into()]).is_none());
        let q8 = PathBuf::from("/m/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf");
        let bf16 = PathBuf::from("/m/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf");
        let renamed = PathBuf::from("/m/Qwen3_TTS_VoiceDesign_Q8.gguf");
        assert_eq!(find_voicedesign_model(&[renamed.clone(), bf16.clone(), q8.clone()]), Some(q8));
        assert_eq!(find_voicedesign_model(&[renamed.clone(), bf16.clone()]), Some(bf16));
        assert_eq!(find_voicedesign_model(std::slice::from_ref(&renamed)), Some(renamed));
        assert_eq!(language_name("de"), "German");
        assert_eq!(language_name("auto"), "auto");
    }
}
