//! BS-RoFormer-SW six-stem voice/audio separation through audio.cpp (`audiocpp_cli --task sep --family bs_roformer`,
//! docs/music-studio.md#separate). Separates a 44.1 kHz stereo WAV into vocals, drums, bass, guitar, piano and other in
//! one shared backbone pass on Vulkan.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::process::{self, Control, Invocation};

/// audio.cpp's family name for BS-RoFormer.
pub const FAMILY: &str = "bs_roformer";
/// Expected sample rate of BS-RoFormer-SW.
pub const SAMPLE_RATE: u32 = 44_100;
/// Package filenames, recommended first (Q8_0 is ~188 MB and measures 0.999995 waveform cosine vs F32).
pub const PACKAGES: [&str; 2] = ["bs-roformer-sw-q8_0.gguf", "bs-roformer-sw-f32.gguf"];
/// Default overlapping inference windows (package default; 2 is ~2× faster, 1 is ~4× faster).
pub const DEFAULT_OVERLAP: u32 = 4;

/// The six learned stems of BS-RoFormer-SW.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stem {
    Vocals,
    Drums,
    Bass,
    Guitar,
    Piano,
    Other,
}

impl Stem {
    /// Display order in the studio (vocals first, then rhythm, harmony, remainder).
    pub const ALL: [Stem; 6] = [Self::Vocals, Self::Drums, Self::Bass, Self::Guitar, Self::Piano, Self::Other];
    /// The five accompaniment stems (summed to derive an instrumental track without vocals).
    pub const NON_VOCAL: [Stem; 5] = [Self::Drums, Self::Bass, Self::Guitar, Self::Piano, Self::Other];

    /// Filename stem audio.cpp writes (`<key>.wav`).
    pub fn key(self) -> &'static str {
        match self {
            Self::Vocals => "vocals",
            Self::Drums => "drums",
            Self::Bass => "bass",
            Self::Guitar => "guitar",
            Self::Piano => "piano",
            Self::Other => "other",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Vocals => "Vocals",
            Self::Drums => "Drums",
            Self::Bass => "Bass",
            Self::Guitar => "Guitar",
            Self::Piano => "Piano",
            Self::Other => "Other",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        let k = s.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|st| st.key() == k)
    }
}

/// One separation run.
#[derive(Debug, Clone, PartialEq)]
pub struct SeparateRequest {
    /// 44.1 kHz stereo WAV prepared for the model.
    pub input: PathBuf,
    /// Directory where audio.cpp writes `<stem>.wav` files.
    pub out_dir: PathBuf,
    /// Overlapping inference windows (1, 2 or 4).
    pub overlap: u32,
}

/// BS-RoFormer-SW GGUF among `files`, the recommended Q8_0 package first.
pub fn find_model(files: &[PathBuf]) -> Option<PathBuf> {
    let package = PACKAGES.iter().find_map(|n| files.iter().find(|p| p.file_name().is_some_and(|f| f == *n)));
    let renamed = || {
        files.iter().find(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "");
            n.ends_with("gguf") && n.contains("roformer") && n.contains("sw")
        })
    };
    package.or_else(renamed).cloned()
}

/// The command line for one BS-RoFormer-SW separation run: offline, Vulkan, float32 WAV stems (avoids double
/// quantization before artlab writes 16-bit dithered WAVs and derived instrumental mixes), and `--log` for progress.
pub fn command(bin: &Path, model: &Path, req: &SeparateRequest, threads: u32) -> Invocation {
    Invocation::new(bin)
        .args(["--task", "sep", "--family", FAMILY, "--mode", "offline", "--backend", "vulkan"])
        .arg("--model")
        .arg(model)
        .arg("--threads")
        .arg(threads.max(1).to_string())
        .arg("--session-option")
        .arg(format!("{FAMILY}.num_overlap={}", req.overlap.clamp(1, 8)))
        .arg("--audio")
        .arg(&req.input)
        .arg("--out-dir")
        .arg(&req.out_dir)
        .args(["--out-format", "float32", "--log"])
}

/// What a BS-RoFormer log line says.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    Frames(u64),
    ChunkSize(u64),
    Step(u64),
    /// One chunk finished inverse STFT (progress tick).
    ChunkDone,
    Assembled,
    Failed(String),
}

pub fn parse_line(line: &str) -> Option<Line> {
    let t = line.trim();
    if let Some(msg) = t.strip_prefix("audiocpp_cli failed:") {
        return Some(Line::Failed(msg.trim().to_string()));
    }
    let (_, rest) = t.split_once("] ").unwrap_or(("", t));
    if let Some(v) = rest.strip_prefix("bs_roformer.session.frames ") {
        return v.trim().parse().ok().map(Line::Frames);
    }
    if let Some(v) = rest.strip_prefix("bs_roformer.session.chunk_size ") {
        return v.trim().parse().ok().map(Line::ChunkSize);
    }
    if let Some(v) = rest.strip_prefix("bs_roformer.session.step ") {
        return v.trim().parse().ok().map(Line::Step);
    }
    if rest.starts_with("bs_roformer.istft_ms ") {
        return Some(Line::ChunkDone);
    }
    if rest.starts_with("bs_roformer.session.assemble_ms ") {
        return Some(Line::Assembled);
    }
    None
}

/// Number of chunks audio.cpp's `plan_audio_chunks` processes for `frames` with hop `step`.
pub fn planned_chunks(frames: u64, step: u64) -> u64 {
    if frames == 0 || step == 0 {
        return 0;
    }
    frames.div_ceil(step)
}

/// Initial time estimate in seconds: ~1.5 s model load + ~0.20 s per second of audio at overlap 4, scaling with overlap.
pub fn estimate_seconds(seconds: f64, overlap: u32) -> f64 {
    let o = overlap.clamp(1, 8) as f64 / DEFAULT_OVERLAP as f64;
    1.5 + seconds.max(1.0) * 0.20 * o
}

/// Run BS-RoFormer-SW on `req.input`, writing all six `<stem>.wav` files into `req.out_dir`.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    bin: &Path,
    model: &Path,
    req: &SeparateRequest,
    threads: u32,
    total_guess: f64,
    log: &Path,
    on: &mut (dyn FnMut(Progress) + Send),
    cancel: &CancellationToken,
) -> Result<Vec<(Stem, PathBuf)>> {
    if !bin.is_file() {
        bail!("audio.cpp not found at {}. {}", bin.display(), crate::catalog::ENGINES_GONE);
    }
    std::fs::create_dir_all(&req.out_dir)?;
    let inv = command(bin, model, req, threads);
    let frames = Arc::new(AtomicU64::new(0));
    let step = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicU64::new(0));
    let assembled = Arc::new(AtomicU64::new(0));
    let failed: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
    let started = Instant::now();
    let first_chunk_at: Arc<std::sync::Mutex<Option<Instant>>> = Arc::default();
    let total_guess = total_guess.max(1.0);

    let (fr, st, dn, asm, fl, fca) =
        (frames.clone(), step.clone(), done.clone(), assembled.clone(), failed.clone(), first_chunk_at.clone());
    let proc = process::run(&inv, log, cancel, move |l| {
        match parse_line(l) {
            Some(Line::Frames(n)) => fr.store(n, Ordering::Relaxed),
            Some(Line::Step(n)) => st.store(n, Ordering::Relaxed),
            Some(Line::ChunkSize(_)) => {}
            Some(Line::ChunkDone) => {
                if dn.fetch_add(1, Ordering::Relaxed) == 0 {
                    *fca.lock().unwrap() = Some(Instant::now());
                }
            }
            Some(Line::Assembled) => asm.store(1, Ordering::Relaxed),
            Some(Line::Failed(m)) => *fl.lock().unwrap() = Some(m),
            None => {}
        }
        Control::Continue
    });
    tokio::pin!(proc);
    let mut tick = tokio::time::interval(Duration::from_millis(350));
    let outcome = loop {
        tokio::select! {
            o = &mut proc => break o?,
            _ = tick.tick() => {
                let elapsed = started.elapsed().as_secs_f64();
                let n = planned_chunks(frames.load(Ordering::Relaxed), step.load(Ordering::Relaxed));
                let k = done.load(Ordering::Relaxed);
                let (phase, fraction, eta) = if assembled.load(Ordering::Relaxed) > 0 {
                    ("Writing stems".into(), 0.98, Some(1.0))
                } else if n > 0 && k > 0 {
                    let frac = ((k as f32 / n as f32) * 0.95).min(0.96);
                    let eta = first_chunk_at.lock().unwrap().map(|t0| {
                        let rate = if k > 1 {
                            t0.elapsed().as_secs_f64() / (k - 1) as f64
                        } else {
                            elapsed / k as f64
                        };
                        (rate * n.saturating_sub(k) as f64).max(1.0) as f32
                    });
                    (format!("Separating ({k}/{n})"), frac, eta)
                } else if n > 0 {
                    ("Separating".into(), (elapsed / total_guess).min(0.15) as f32, Some((total_guess - elapsed).max(1.0) as f32))
                } else {
                    ("Loading BS-RoFormer-SW".into(), (elapsed / total_guess).min(0.10) as f32, Some((total_guess - elapsed).max(1.0) as f32))
                };
                on(Progress { phase, fraction: Some(fraction), eta_secs: eta });
            }
        }
    };
    if !outcome.success() {
        let why = failed.lock().unwrap().take().or(outcome.last_line).unwrap_or_else(|| "no reason given".into());
        bail!("BS-RoFormer-SW stopped: {why} (log: {})", log.display());
    }
    let mut out = Vec::with_capacity(Stem::ALL.len());
    for stem in Stem::ALL {
        let path = req.out_dir.join(format!("{}.wav", stem.key()));
        if !path.is_file() {
            bail!("BS-RoFormer-SW did not write {} (log: {})", path.display(), log.display());
        }
        out.push((stem, path));
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_and_log_parsing() {
        let req = SeparateRequest { input: "/w/in.wav".into(), out_dir: "/w/stems".into(), overlap: 2 };
        let inv = command(Path::new("/usr/bin/audiocpp_cli"), Path::new("/m/bs-roformer-sw-q8_0.gguf"), &req, 6);
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let has = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(has("--task", "sep") && has("--family", "bs_roformer") && has("--backend", "vulkan"));
        assert!(has("--model", "/m/bs-roformer-sw-q8_0.gguf") && has("--threads", "6"));
        assert!(has("--session-option", "bs_roformer.num_overlap=2"));
        assert!(has("--audio", "/w/in.wav") && has("--out-dir", "/w/stems") && has("--out-format", "float32"));
        assert!(args.contains(&"--log".to_string()));

        assert_eq!(parse_line("[TRACE ts=1] bs_roformer.session.frames 2646000"), Some(Line::Frames(2_646_000)));
        assert_eq!(parse_line("[TRACE ts=1] bs_roformer.session.chunk_size 588800"), Some(Line::ChunkSize(588_800)));
        assert_eq!(parse_line("[TRACE ts=1] bs_roformer.session.step 147200"), Some(Line::Step(147_200)));
        assert_eq!(parse_line("[TIMING ts=1] bs_roformer.istft_ms 12.3"), Some(Line::ChunkDone));
        assert_eq!(parse_line("[TIMING ts=1] bs_roformer.session.assemble_ms 44.1"), Some(Line::Assembled));
        assert_eq!(parse_line("audiocpp_cli failed: bad wav"), Some(Line::Failed("bad wav".into())));
        assert_eq!(parse_line("[TIMING ts=1] bs_roformer.stft_ms 3.2"), None);
        assert_eq!(planned_chunks(588_800, 147_200), 4);
        assert_eq!(planned_chunks(0, 147_200), 0);
    }

    #[test]
    fn finds_model_and_parses_stems() {
        assert!(find_model(&["/m/ace-music-v1-flash-q8_0.gguf".into()]).is_none());
        let q8 = PathBuf::from("/m/bs-roformer-sw-q8_0.gguf");
        let f32_p = PathBuf::from("/m/bs-roformer-sw-f32.gguf");
        let renamed = PathBuf::from("/m/BS_RoFormer_SW_6stem.gguf");
        assert_eq!(find_model(&[renamed.clone(), f32_p.clone(), q8.clone()]), Some(q8));
        assert_eq!(find_model(&[renamed.clone(), f32_p.clone()]), Some(f32_p));
        assert_eq!(find_model(std::slice::from_ref(&renamed)), Some(renamed));
        assert_eq!(Stem::from_key("Vocals"), Some(Stem::Vocals));
        assert_eq!(Stem::from_key("piano"), Some(Stem::Piano));
        assert_eq!(Stem::from_key("unknown"), None);
        assert!(estimate_seconds(60.0, 4) > estimate_seconds(60.0, 2));
        assert!(estimate_seconds(60.0, 2) > estimate_seconds(60.0, 1));
    }
}
