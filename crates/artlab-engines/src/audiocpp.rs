//! audio.cpp (`audiocpp_cli`) running ACE Music V1 Flash: music from a description and lyrics (docs/music-studio.md).
//! One process per try (the model loads in ~4 s). The engine prints no progress while it composes, so the bar is a
//! time estimate from the spike (docs/music-studio.md#engine-and-time), and the phase follows the few lines it does print.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::process::{self, Control, Invocation};

/// audio.cpp's command-line program.
pub const BINARY: &str = "audiocpp_cli";
/// audio.cpp's name for the model family.
pub const FAMILY: &str = "ace_music";
/// The packages, the recommended one first (Q8_0: all lyric lines kept where Q4_0 lost two of eight; docs/music-studio.md).
pub const PACKAGES: [&str; 3] = ["ace-music-v1-flash-q8_0.gguf", "ace-music-v1-flash-f16.gguf", "ace-music-v1-flash-q4_0.gguf"];
/// The model's limits and defaults (its spec, `ace_music.json`).
pub const MIN_SECONDS: f32 = 5.0;
pub const MAX_SECONDS: f32 = 600.0;
pub const STEPS: u32 = 15;
pub const LOOP_DEPTH: u32 = 2;
/// The attribution the licence asks for (§3): the text "ACE Music" linked to its site.
pub const ATTRIBUTION: &str = "ACE Music";
pub const ATTRIBUTION_URL: &str = "https://acemusic.ai";

/// The lyric languages ACE Music V1 Flash knows (`lyric_language.json` in its GGUF), with English names.
pub const LANGUAGES: [(&str, &str); 50] = [
    ("en", "English"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("sv", "Swedish"),
    ("nb", "Norwegian"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("is", "Icelandic"),
    ("cs", "Czech"),
    ("sk", "Slovak"),
    ("hu", "Hungarian"),
    ("ro", "Romanian"),
    ("bg", "Bulgarian"),
    ("hr", "Croatian"),
    ("sr", "Serbian"),
    ("uk", "Ukrainian"),
    ("el", "Greek"),
    ("tr", "Turkish"),
    ("ar", "Arabic"),
    ("he", "Hebrew"),
    ("fa", "Persian"),
    ("ur", "Urdu"),
    ("hi", "Hindi"),
    ("bn", "Bengali"),
    ("pa", "Punjabi"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("id", "Indonesian"),
    ("ms", "Malay"),
    ("tl", "Tagalog"),
    ("sw", "Swahili"),
    ("zu", "Zulu"),
    ("af", "Afrikaans"),
    ("az", "Azerbaijani"),
    ("kk", "Kazakh"),
    ("ca", "Catalan"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("la", "Latin"),
];

/// The English name of a language code ("auto" and unknown codes as they are).
pub fn language_name(code: &str) -> &str {
    LANGUAGES.iter().find(|(c, _)| *c == code).map_or(code, |(_, n)| n)
}

/// The flow integration method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Sampler {
    #[default]
    Ab3,
    Euler,
}

impl Sampler {
    pub fn id(self) -> &'static str {
        match self {
            Sampler::Ab3 => "ab3",
            Sampler::Euler => "euler",
        }
    }
}

/// One song to make.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicRequest {
    /// The description of the music (`--text`).
    pub text: String,
    /// Lyrics with optional section labels; empty: instrumental.
    pub lyrics: String,
    pub seconds: f32,
    /// A code from [`LANGUAGES`], or "auto".
    pub language: String,
    pub seed: u64,
    pub steps: u32,
    pub sampler: Sampler,
    /// Visits to the shared language-model core, 1–3.
    pub loop_depth: u32,
    /// Write an ABC score before the music tokens.
    pub score: bool,
}

/// ACE Music V1 Flash's GGUF among `files`, the recommended package first.
pub fn find_model(files: &[PathBuf]) -> Option<PathBuf> {
    let package = PACKAGES.iter().find_map(|n| files.iter().find(|p| p.file_name().is_some_and(|f| f == *n)));
    // Another name for one of the packages (a renamed download).
    let renamed = || {
        files.iter().find(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().replace(['-', '_', '.', ' '], "");
            n.ends_with("gguf") && n.contains("acemusic") && n.contains("flash")
        })
    };
    package.or_else(renamed).cloned()
}

/// The command line for one song: offline, Vulkan, a limiter to −1 dBFS instead of hard clipping, and `--log` for the
/// lines [`parse_line`] reads.
pub fn command(bin: &Path, model: &Path, req: &MusicRequest, out: &Path, threads: u32) -> Invocation {
    let mut inv = Invocation::new(bin)
        .args(["--task", "gen", "--family", FAMILY, "--mode", "offline", "--backend", "vulkan"])
        .arg("--model")
        .arg(model)
        .arg("--threads")
        .arg(threads.max(1).to_string())
        .arg("--text")
        .arg(&req.text)
        .arg("--seed")
        .arg(req.seed.to_string())
        .arg("--request-option")
        .arg(format!("duration_sec={}", req.seconds.clamp(MIN_SECONDS, MAX_SECONDS)))
        .arg("--request-option")
        .arg(format!("num_inference_steps={}", req.steps.max(1)))
        .arg("--request-option")
        .arg(format!("sampler_mode={}", req.sampler.id()))
        .arg("--request-option")
        .arg(format!("loop_depth={}", req.loop_depth.clamp(1, 3)))
        .arg("--request-option")
        .arg(format!("language={}", if req.language.trim().is_empty() { "auto" } else { req.language.trim() }));
    if !req.lyrics.trim().is_empty() {
        inv = inv.arg("--request-option").arg(format!("lyrics={}", req.lyrics.trim()));
    }
    if req.score {
        inv = inv.arg("--request-option").arg("generate_score=true");
    }
    inv.args(["--peak-policy", "lookahead", "--ceiling-dbfs", "-1", "--out-format", "pcm16"]).arg("--out").arg(out).arg("--log")
}

/// What a log line says.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    /// The plan (caption, tempo, structure) is written: the music tokens come next.
    Planned,
    /// The first audio is rendered.
    FirstAudio,
    /// All music tokens are made (40 ms each).
    Tokens(u32),
    /// The engine gave up, with its reason.
    Failed(String),
}

pub fn parse_line(line: &str) -> Option<Line> {
    let t = line.trim();
    if let Some(msg) = t.strip_prefix("audiocpp_cli failed:") {
        return Some(Line::Failed(msg.trim().to_string()));
    }
    let (_, rest) = t.split_once("] ").unwrap_or(("", t));
    if rest.starts_with("ace_music.plan.tokens") {
        return Some(Line::Planned);
    }
    if rest.starts_with("session.ttfa_ms") {
        return Some(Line::FirstAudio);
    }
    rest.strip_prefix("ace_music.music.tokens ").and_then(|n| n.trim().parse().ok()).map(Line::Tokens)
}

/// Seconds a try takes on the RX 9070: ~4.5 s of load and plan, then 0.47 s per second of music at 15 steps
/// (docs/music-studio.md#engine-and-time;
/// the steps scale the DiT's share, about a third).
pub fn estimate_seconds(seconds: f32, steps: u32) -> f64 {
    let steps = steps.max(1) as f64 / STEPS as f64;
    4.5 + seconds as f64 * 0.47 * (0.67 + 0.33 * steps)
}

/// Run one try: `out` is the WAV. Progress is time passing against `total`, the seconds it should take; the phase
/// follows the engine's lines.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    bin: &Path,
    model: &Path,
    req: &MusicRequest,
    out: &Path,
    threads: u32,
    total: f64,
    log: &Path,
    on: &mut (dyn FnMut(Progress) + Send),
    cancel: &CancellationToken,
) -> Result<()> {
    if !bin.is_file() {
        bail!("audio.cpp not found at {}. {}", bin.display(), crate::catalog::ENGINES_GONE);
    }
    let inv = command(bin, model, req, out, threads);
    // 0 loading, 1 composing, 2 rendering.
    let phase = Arc::new(AtomicU8::new(0));
    let failed: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
    let started = Instant::now();
    let total = total.max(1.0);
    let p2 = phase.clone();
    let f2 = failed.clone();
    let proc = process::run(&inv, log, cancel, move |l| {
        match parse_line(l) {
            Some(Line::Planned) => p2.store(1, Ordering::Relaxed),
            Some(Line::FirstAudio | Line::Tokens(_)) => p2.store(2, Ordering::Relaxed),
            Some(Line::Failed(m)) => *f2.lock().unwrap() = Some(m),
            None => {}
        }
        Control::Continue
    });
    tokio::pin!(proc);
    let mut tick = tokio::time::interval(Duration::from_millis(500));
    let outcome = loop {
        tokio::select! {
            o = &mut proc => break o?,
            _ = tick.tick() => {
                let t = started.elapsed().as_secs_f64();
                let name = match phase.load(Ordering::Relaxed) {
                    0 => "Loading ACE Music",
                    1 => "Composing",
                    _ => "Rendering",
                };
                // Never full before it is done.
                let fraction = (t / total).min(0.97) as f32;
                on(Progress { phase: name.into(), fraction: Some(fraction), eta_secs: Some((total - t).max(1.0) as f32) });
            }
        }
    };
    if !outcome.success() || !out.is_file() {
        let why = failed.lock().unwrap().take().or(outcome.last_line).unwrap_or_else(|| "no reason given".into());
        bail!("ACE Music stopped: {why} (log: {})", log.display());
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

/// `audio.cpp dev · 7c0253d24 2026-12-17` and whether its build has Vulkan, from `--version`.
pub fn version(bin: &Path) -> Option<(String, bool)> {
    let out = std::process::Command::new(bin).arg("--version").output().ok()?;
    parse_version(&String::from_utf8_lossy(&out.stdout))
}

/// Whether `bin` has the given model family compiled in (from `--list-loaders`).
pub fn has_loader(bin: &Path, family: &str) -> bool {
    let Ok(out) = std::process::Command::new(bin).arg("--list-loaders").output() else {
        return false;
    };
    parse_loaders(&String::from_utf8_lossy(&out.stdout)).iter().any(|f| f == family)
}

pub fn parse_loaders(text: &str) -> Vec<String> {
    text.lines().filter_map(|l| l.split_once(':').map(|(name, _)| name.trim().to_string())).filter(|n| !n.is_empty()).collect()
}

pub fn parse_version(text: &str) -> Option<(String, bool)> {
    let mut lines = text.lines();
    let name = lines.next()?.trim().to_string();
    let mut v = name;
    let mut vulkan = false;
    for l in lines {
        let l = l.trim();
        if let Some(g) = l.strip_prefix("git:") {
            v = format!("{v} · {}", g.trim());
        }
        if let Some(b) = l.strip_prefix("backends:") {
            vulkan = b.split(',').any(|x| x.trim() == "vulkan");
        }
    }
    Some((v, vulkan))
}

/// Where a song is written while the engine works (beside its final place, renamed when finished).
pub fn work_path(out: &Path) -> PathBuf {
    out.with_extension("part.wav")
}

/// Check that `out` holds sound.
pub fn check_output(out: &Path) -> Result<f64> {
    let secs = artlab_core::sound::seconds_of(out).with_context(|| format!("{} isn't a WAV file", out.display()))?;
    if secs <= 0.0 {
        bail!("ACE Music made an empty file");
    }
    Ok(secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> MusicRequest {
        MusicRequest {
            text: "a tavern song".into(),
            lyrics: "[Verse]\nRaise your cup".into(),
            seconds: 700.0,
            language: "".into(),
            seed: 7,
            steps: 15,
            sampler: Sampler::Euler,
            loop_depth: 9,
            score: true,
        }
    }

    #[test]
    fn command_line() {
        let inv = command(Path::new("/usr/bin/audiocpp_cli"), Path::new("/m/a.gguf"), &req(), Path::new("/o/music-1.wav"), 8);
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let has = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(has("--family", "ace_music") && has("--backend", "vulkan") && has("--model", "/m/a.gguf"));
        assert!(has("--text", "a tavern song") && has("--seed", "7") && has("--out", "/o/music-1.wav"));
        assert!(has("--request-option", "duration_sec=600"), "clamped to the model's limit: {args:?}");
        assert!(has("--request-option", "loop_depth=3"));
        assert!(has("--request-option", "language=auto"), "empty language: the model decides");
        assert!(has("--request-option", "lyrics=[Verse]\nRaise your cup"));
        assert!(has("--request-option", "generate_score=true") && has("--request-option", "sampler_mode=euler"));
        assert!(has("--peak-policy", "lookahead") && args.contains(&"--log".to_string()));
        let mut r = req();
        r.lyrics = "  ".into();
        r.score = false;
        let args: Vec<String> =
            command(Path::new("x"), Path::new("m"), &r, Path::new("o"), 0).args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(!args.iter().any(|a| a.starts_with("lyrics=") || a.starts_with("generate_score")), "instrumental: {args:?}");
        assert!(args.windows(2).any(|w| w[0] == "--threads" && w[1] == "1"));
    }

    #[test]
    fn log_lines() {
        assert_eq!(parse_line("[TRACE ts=20261218-153318] ace_music.plan.tokens 174"), Some(Line::Planned));
        assert_eq!(parse_line("[TIMING ts=20261218-153323] session.ttfa_ms 6961.88065"), Some(Line::FirstAudio));
        assert_eq!(parse_line("[TRACE ts=20261218-153326] ace_music.music.tokens 500"), Some(Line::Tokens(500)));
        assert_eq!(
            parse_line("audiocpp_cli failed: --text-out was requested but the task result has no text output"),
            Some(Line::Failed("--text-out was requested but the task result has no text output".into()))
        );
        assert_eq!(parse_line("[TIMING ts=1] ace_music.lm.buffer_mb 7.8"), None);
        assert_eq!(parse_line("ggml_vulkan: Found 1 Vulkan devices:"), None);
    }

    #[test]
    fn finds_the_model_and_reads_the_version() {
        assert!(find_model(&["/m/yue2-3b-q8_0.gguf".into()]).is_none());
        let q8 = PathBuf::from("/m/ace/ace-music-v1-flash-q8_0.gguf");
        let renamed = PathBuf::from("/m/ACE_Music_V1_Flash.Q5_K.gguf");
        assert_eq!(find_model(&[renamed.clone(), "/m/ace-music-v1-flash-q4_0.gguf".into(), q8.clone()]), Some(q8), "Q8_0 first");
        assert_eq!(find_model(&[renamed.clone()]), Some(renamed), "a renamed file is found too");
        let v = parse_version("audio.cpp dev\ngit: 7c0253d24 2026-12-17\nbuild: Release\nbackends: cpu,vulkan\n").unwrap();
        assert_eq!(v, ("audio.cpp dev · 7c0253d24 2026-12-17".into(), true));
        assert!(!parse_version("audio.cpp dev\nbackends: cpu\n").unwrap().1);
        assert_eq!(language_name("ja"), "Japanese");
        assert_eq!(language_name("auto"), "auto");
        assert_eq!(
            parse_loaders("registered_loaders=2\nace_music: gen (offline)\nbs_roformer: sep (offline)\n"),
            vec!["ace_music".to_string(), "bs_roformer".to_string()]
        );
    }

    #[test]
    fn estimate_matches_the_spike() {
        // docs/music-studio.md#engine-and-time: 20 s took 13.8 s, 120 s took 60.5 s.
        assert!((estimate_seconds(20.0, 15) - 13.8).abs() < 1.5);
        assert!((estimate_seconds(120.0, 15) - 60.5).abs() < 2.0);
        assert!(estimate_seconds(120.0, 30) > estimate_seconds(120.0, 15));
    }
}
