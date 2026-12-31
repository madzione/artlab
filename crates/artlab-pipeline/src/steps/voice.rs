//! Music › Voice designer & Voice conversion (docs/music-studio.md#voice-conversion):
//! - Voice designer: synthesize a custom voice from a natural-language description with Qwen3-TTS 1.7B VoiceDesign
//!   (audio.cpp, Vulkan) and save it as a reusable [`VoiceProfile`].
//! - Voice import: bring in any existing audio/video sample (or a song's separated vocals stem) + optional transcript
//!   as a reusable [`VoiceProfile`] (24 kHz mono WAV).
//! - Voice conversion: convert an isolated vocal stem to a target voice with SoulX-Singer SVC (audio.cpp, Vulkan),
//!   optionally matching vocal loudness and mixing back with the song's accompaniment into a new version with its
//!   stems attached.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use artlab_core::library::version_unit;
use artlab_core::plan::{Have, Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::sound::Sound;
use artlab_core::stems::{StemEntry, VersionStems, stem_rel_path, stems_dir_name};
use artlab_core::voices::{self, AUDIO_FILE, VoiceProfile, VoiceSource};
use artlab_core::{AssetId, Library, Settings, StepState};
use artlab_engines::Progress;
use artlab_engines::audiocpp;
use artlab_engines::catalog::Resolved;
use artlab_engines::qwen3_tts::{self, VoiceDesignRequest};
use artlab_engines::soulx_singer::{self, SvcRequest};
use artlab_engines::video::ffmpeg;
use chrono::Local;
use tokio_util::sync::CancellationToken;

use super::On;

/// Queue labels for voice jobs.
pub const DESIGNING_VOICE: &str = "Designing voice";
pub const IMPORTING_VOICE: &str = "Importing voice";
pub const CONVERTING_VOICE: &str = "Converting voice";

/// Default sample sentence when the user leaves the Voice Designer text box empty.
pub const DEFAULT_SAMPLE_TEXT: &str =
    "Under the silver glow of midnight, every note carries a story waiting to be heard across the quiet room.";

/// One Voice Designer job (Qwen3-TTS 1.7B VoiceDesign).
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceDesignJob {
    /// Display name for the saved voice (derived from `instruct` if empty).
    pub name: String,
    /// Natural-language description of the voice (`--instruct`).
    pub instruct: String,
    /// Sample line spoken in the designed voice (`--text`).
    pub text: String,
    /// Language code from [`qwen3_tts::LANGUAGES`], or `"auto"`.
    pub language: String,
    pub seed: u64,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    /// When set, replace this existing voice's audio and metadata instead of creating a new voice.
    pub overwrite_id: Option<String>,
}

impl Default for VoiceDesignJob {
    fn default() -> Self {
        Self {
            name: String::new(),
            instruct: String::new(),
            text: DEFAULT_SAMPLE_TEXT.into(),
            language: "auto".into(),
            seed: 42,
            temperature: qwen3_tts::DEFAULT_TEMPERATURE,
            top_k: qwen3_tts::DEFAULT_TOP_K,
            top_p: qwen3_tts::DEFAULT_TOP_P,
            repetition_penalty: qwen3_tts::DEFAULT_REPETITION_PENALTY,
            overwrite_id: None,
        }
    }
}

/// One voice import job (existing audio file or separated vocals stem -> saved [`VoiceProfile`]).
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceImportJob {
    pub name: String,
    pub source: PathBuf,
    /// Optional transcript / sample text for this voice.
    pub text: String,
    /// Optional notes / description for this voice.
    pub notes: String,
    /// When captured from a Library song's separated vocals stem.
    pub from_asset: Option<AssetId>,
    pub from_unit: Option<String>,
    /// Optional duration cap in seconds (default `Some(soulx_singer::MAX_REF_SECONDS)`).
    pub max_seconds: Option<f64>,
}

/// One Singing Voice Conversion job (SoulX-Singer SVC).
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceConvertJob {
    /// Song asset being converted (`None`: standalone vocal audio file on disk -> new song).
    pub source_asset: Option<AssetId>,
    pub source_name: String,
    pub source_version_index: Option<usize>,
    pub source_unit: Option<String>,
    /// Isolated source vocals WAV (required).
    pub vocals: PathBuf,
    /// Accompaniment stems attached to the source version: `(key, label, abs_path)`.
    pub accompaniment: Vec<(String, String, PathBuf)>,
    /// Saved voice id if converted with a saved [`VoiceProfile`].
    pub voice_id: Option<String>,
    /// Human-readable target voice name (for provenance and WAV tags).
    pub voice_name: String,
    /// Target voice audio file (either `<voice>/voice.wav` or a one-off audio file / vocal stem).
    pub voice_ref: PathBuf,
    /// Optional transcript / notes carried for provenance.
    pub voice_text: String,
    /// Recombine converted vocals with accompaniment into a full song version (and attach stems).
    pub mix_with_accompaniment: bool,
    /// Match converted vocals' loudness to the original vocals stem before applying `vocal_gain_db`.
    pub match_vocal_level: bool,
    /// Extra gain applied to the converted vocals in dB (−12..+12).
    pub vocal_gain_db: f32,
    pub steps: u32,
    pub guidance: f32,
    pub pitch_shift: i32,
    pub auto_pitch_shift: bool,
    pub seed: u64,
    /// Known source vocal duration in seconds (for timing estimates; 0 when unknown).
    pub seconds: f64,
}

/// Result of [`run_convert`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertedOutput {
    pub asset: AssetId,
    pub version_index: usize,
    pub unit: String,
    pub file: PathBuf,
    pub mixed: bool,
}

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(parent: &Path, tag: &str) -> Result<Self> {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = parent.join(format!("{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn next_log(lib: &Library, tag: &str) -> Result<PathBuf> {
    static LOG_N: AtomicU64 = AtomicU64::new(0);
    let log = lib.logs().join(format!("{tag}-{}-{}.log", std::process::id(), LOG_N.fetch_add(1, Ordering::Relaxed)));
    if let Some(p) = log.parent() {
        std::fs::create_dir_all(p)?;
    }
    Ok(log)
}

fn voice_info(name: &str, engine: &str, comment: &str) -> Vec<(&'static str, String)> {
    vec![
        ("INAM", name.to_string()),
        ("ISFT", format!("artlab {} · {engine}", env!("CARGO_PKG_VERSION"))),
        ("ICMT", comment.to_string()),
        ("ICRD", Local::now().format("%Y-%m-%d").to_string()),
    ]
}

fn default_voice_name(name: &str, fallback: &str) -> String {
    let n = name.trim();
    if !n.is_empty() {
        return n.chars().take(60).collect();
    }
    let f = fallback.trim();
    if !f.is_empty() {
        let short: String = f.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
        return short.chars().take(48).collect();
    }
    "Custom voice".into()
}

/// Synthesize a custom voice sample with Qwen3-TTS 1.7B VoiceDesign and save it as a [`VoiceProfile`].
#[allow(clippy::too_many_arguments)]
pub async fn run_design(
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &VoiceDesignJob,
    expect: f64,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<VoiceProfile> {
    let text = if job.text.trim().is_empty() { DEFAULT_SAMPLE_TEXT } else { job.text.trim() };
    let instruct = job.instruct.trim();
    if instruct.is_empty() {
        bail!("Describe the voice you want to design first.");
    }
    let model = r.qwen3_tts_voicedesign().context(
        "Voice designer needs Qwen3-TTS 1.7B VoiceDesign (~2.8 GB). Download it in Setup › Music, or put \
         qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf in your model folders.",
    )?;
    if !r.audiocpp.is_file() {
        bail!("Voice designer needs audio.cpp: {} not found. Install it (with Vulkan) or set its path in Setup.", r.audiocpp.display());
    }
    let bin_check = r.audiocpp.clone();
    let has_loader = tokio::task::spawn_blocking(move || audiocpp::has_loader(&bin_check, qwen3_tts::FAMILY)).await.unwrap_or(false);
    if !has_loader {
        bail!(
            "This audio.cpp build ({}) does not include qwen3_tts. Rebuild engines (packaging/build.sh engines --only audiocpp) \
             or choose an audio.cpp build with qwen3_tts in Setup › Engines.",
            r.audiocpp.display()
        );
    }

    let started = std::time::Instant::now();
    let work = WorkDir::new(&lib.words_work(), "vdes")?;
    let log = next_log(lib, "vdes")?;
    let raw_wav = work.path().join("designed.wav");

    let req = VoiceDesignRequest {
        text: text.to_string(),
        instruct: instruct.to_string(),
        language: job.language.clone(),
        seed: job.seed,
        temperature: job.temperature,
        top_k: job.top_k,
        top_p: job.top_p,
        repetition_penalty: job.repetition_penalty,
        max_tokens: None,
    };
    qwen3_tts::run(&r.audiocpp, &model, &req, &raw_wav, s.music.threads, expect, &log, on, cancel).await?;
    let engine_version = {
        let bin = r.audiocpp.clone();
        tokio::task::spawn_blocking(move || audiocpp::version(&bin).map(|(v, _)| v)).await.ok().flatten()
    };

    on(Progress::new("Saving voice", Some(0.98)));
    let lib_owned = lib.clone();
    let job_owned = job.clone();
    let model_owned = model.clone();
    let text_owned = text.to_string();
    let instruct_owned = instruct.to_string();
    let secs = started.elapsed().as_secs_f64();

    let profile = tokio::task::spawn_blocking(move || -> Result<VoiceProfile> {
        let sound = Sound::read(&raw_wav).context("reading designed voice WAV")?;
        if sound.seconds() <= 0.1 {
            bail!("Qwen3-TTS VoiceDesign produced silence or empty audio");
        }
        let voice_name = default_voice_name(&job_owned.name, &instruct_owned);
        let (id, vdir) =
            match job_owned.overwrite_id.as_deref().and_then(|oid| voices::find_dir(&lib_owned, oid).map(|d| (oid.to_string(), d))) {
                Some(pair) => pair,
                None => {
                    let id = voices::new_id(&lib_owned, &voice_name);
                    let dir = voices::target_dir(&lib_owned, &id)?;
                    (id, dir)
                }
            };
        std::fs::create_dir_all(&vdir)?;
        let dest_wav = vdir.join(AUDIO_FILE);
        let comment = format!("Designed voice ({instruct_owned}) with Qwen3-TTS 1.7B VoiceDesign.");
        sound.write(&dest_wav, 16, &voice_info(&voice_name, "audio.cpp · Qwen3-TTS VoiceDesign", &comment))?;

        let settings = serde_json::json!({
            "tool": "voice_design",
            "voice_id": id,
            "voice_name": voice_name,
            "instruct": instruct_owned,
            "text": text_owned,
            "language": job_owned.language,
            "seed": job_owned.seed,
            "temperature": job_owned.temperature,
            "top_k": job_owned.top_k,
            "top_p": job_owned.top_p,
            "repetition_penalty": job_owned.repetition_penalty,
            "seconds": sound.seconds(),
            "sample_rate": sound.rate,
            "channels": sound.channels,
            "model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "package": model_owned.file_name().map(|n| n.to_string_lossy().into_owned()),
        });
        let mut rec =
            Record::new("voice", "audio.cpp audiocpp_cli", FileRef::of(&dest_wav)?, &["qwen3-tts-voicedesign", "audio.cpp"], settings);
        rec.engine_version = engine_version;
        rec.models = vec![ModelFile { role: "voice_design".into(), file: model_owned.display().to_string(), sha256: None }];
        rec.seconds = Some(secs);
        rec.write()?;

        let profile = VoiceProfile {
            id,
            name: voice_name,
            created: Local::now(),
            seconds: sound.seconds(),
            source: VoiceSource::Designed {
                instruct: instruct_owned.clone(),
                text: text_owned.clone(),
                language: job_owned.language.clone(),
                seed: job_owned.seed,
            },
            text: text_owned,
            notes: instruct_owned,
            hidden: lib_owned.hides_new(),
        };
        voices::write_profile(&vdir, &profile)?;
        Ok(profile)
    })
    .await
    .context("saving designed voice panicked")??;

    on(Progress::new("Done", Some(1.0)));
    tracing::info!("designed voice {} ({:.1} s) in {secs:.1} s", profile.id, profile.seconds);
    Ok(profile)
}

/// Import an existing audio sample (or a song's separated vocals stem) as a reusable [`VoiceProfile`].
pub async fn run_import(lib: &Library, job: &VoiceImportJob, cancel: &CancellationToken) -> Result<VoiceProfile> {
    if !job.source.is_file() {
        bail!("Voice sample not found: {}", job.source.display());
    }
    let work = WorkDir::new(&lib.words_work(), "vimp")?;
    let log = next_log(lib, "vimp")?;
    let staged_wav = work.path().join("voice_24k.wav");
    ffmpeg::run(&ffmpeg::voice_ref_wav(&job.source, &staged_wav, job.max_seconds), &log, cancel)
        .await
        .with_context(|| format!("converting voice sample {}", job.source.display()))?;

    let lib_owned = lib.clone();
    let job_owned = job.clone();
    tokio::task::spawn_blocking(move || -> Result<VoiceProfile> {
        let sound = Sound::read(&staged_wav).context("reading imported voice sample")?;
        if sound.seconds() < 0.1 {
            bail!("Voice sample {} is too short (need at least 0.1 s of audio)", job_owned.source.display());
        }
        let orig_name = job_owned.source.file_name().map(|n| n.to_string_lossy().into_owned());
        let stem_fallback = job_owned.source.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_default();
        let voice_name = default_voice_name(&job_owned.name, &stem_fallback);
        let id = voices::new_id(&lib_owned, &voice_name);
        let vdir = voices::target_dir(&lib_owned, &id)?;
        std::fs::create_dir_all(&vdir)?;
        let dest_wav = vdir.join(AUDIO_FILE);
        let comment = format!("Imported voice sample ({}).", orig_name.as_deref().unwrap_or("audio"));
        sound.write(&dest_wav, 16, &voice_info(&voice_name, "FFmpeg", &comment))?;

        let settings = serde_json::json!({
            "tool": "voice_import",
            "voice_id": id,
            "voice_name": voice_name,
            "from_file": orig_name,
            "from_asset": job_owned.from_asset,
            "from_unit": job_owned.from_unit,
            "text": job_owned.text,
            "notes": job_owned.notes,
            "seconds": sound.seconds(),
            "sample_rate": sound.rate,
            "channels": sound.channels,
        });
        let mut rec = Record::new("voice", "FFmpeg", FileRef::of(&dest_wav)?, &["ffmpeg"], settings);
        rec.inherit_licences(&job_owned.source);
        rec.inputs.push(FileRef::of(&job_owned.source)?);
        rec.write()?;

        let profile = VoiceProfile {
            id,
            name: voice_name,
            created: Local::now(),
            seconds: sound.seconds(),
            source: VoiceSource::Sample { original_file: orig_name, from_asset: job_owned.from_asset, from_unit: job_owned.from_unit },
            text: job_owned.text,
            notes: job_owned.notes,
            hidden: lib_owned.hides_new(),
        };
        voices::write_profile(&vdir, &profile)?;
        Ok(profile)
    })
    .await
    .context("importing voice sample panicked")?
}

/// Convert an isolated vocal stem to a target voice with SoulX-Singer SVC, optionally mixing it back with the
/// song's accompaniment into a new version with its stems attached.
#[allow(clippy::too_many_arguments)]
pub async fn run_convert(
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &VoiceConvertJob,
    expect: f64,
    on: On<'_>,
    made: &mut (dyn FnMut(&AssetId) + Send),
    cancel: &CancellationToken,
) -> Result<ConvertedOutput> {
    if !job.vocals.is_file() {
        bail!("Isolated vocals stem not found: {}. Separate the song first.", job.vocals.display());
    }
    if !job.voice_ref.is_file() {
        bail!("Target voice sample not found: {}", job.voice_ref.display());
    }
    let model = r.soulx_singer_svc().context(
        "Voice conversion needs SoulX-Singer SVC (~1.6 GB). Download it in Setup › Music, or put \
         soulx-singer-svc-q8_0.gguf in your model folders.",
    )?;
    if !r.audiocpp.is_file() {
        bail!("Voice conversion needs audio.cpp: {} not found. Install it (with Vulkan) or set its path in Setup.", r.audiocpp.display());
    }
    let bin_check = r.audiocpp.clone();
    let has_loader = tokio::task::spawn_blocking(move || audiocpp::has_loader(&bin_check, soulx_singer::FAMILY)).await.unwrap_or(false);
    if !has_loader {
        bail!(
            "This audio.cpp build ({}) does not include soulx_singer. Rebuild engines (packaging/build.sh engines --only audiocpp) \
             or choose an audio.cpp build with soulx_singer in Setup › Engines.",
            r.audiocpp.display()
        );
    }

    let started = std::time::Instant::now();
    let work = WorkDir::new(&lib.words_work(), "svc")?;
    let log = next_log(lib, "svc")?;

    on(Progress::new("Preparing vocals and reference voice", Some(0.02)));
    let src_24k = work.path().join("vocals_24k.wav");
    let ref_24k = work.path().join("voice_ref_24k.wav");
    ffmpeg::run(&ffmpeg::voice_ref_wav(&job.vocals, &src_24k, None), &log, cancel)
        .await
        .with_context(|| format!("preparing vocals {}", job.vocals.display()))?;
    ffmpeg::run(&ffmpeg::voice_ref_wav(&job.voice_ref, &ref_24k, Some(soulx_singer::MAX_REF_SECONDS)), &log, cancel)
        .await
        .with_context(|| format!("preparing target voice {}", job.voice_ref.display()))?;

    let raw_out = work.path().join("converted_24k.wav");
    let req = SvcRequest {
        source: src_24k,
        voice_ref: ref_24k,
        steps: job.steps.max(1),
        guidance: job.guidance,
        pitch_shift: job.pitch_shift.clamp(soulx_singer::MIN_PITCH_SHIFT, soulx_singer::MAX_PITCH_SHIFT),
        auto_pitch_shift: job.auto_pitch_shift,
        seed: job.seed,
    };
    soulx_singer::run(&r.audiocpp, &model, &req, &raw_out, s.music.threads, expect, &log, on, cancel).await?;
    let engine_version = {
        let bin = r.audiocpp.clone();
        tokio::task::spawn_blocking(move || audiocpp::version(&bin).map(|(v, _)| v)).await.ok().flatten()
    };

    // Decide output sample rate & channels: match accompaniment when mixing, else match source vocals (or 44.1 kHz stereo).
    let will_mix = job.mix_with_accompaniment && !job.accompaniment.is_empty();
    let format_probe = if will_mix {
        job.accompaniment.iter().find(|(k, _, _)| k == "instrumental").or_else(|| job.accompaniment.first()).map(|(_, _, p)| p.clone())
    } else {
        Some(job.vocals.clone())
    };
    let (target_rate, target_ch) =
        tokio::task::spawn_blocking(move || format_probe.and_then(|p| artlab_core::sound::format_of(&p)).unwrap_or((44_100, 2)))
            .await
            .unwrap_or((44_100, 2));

    on(Progress::new(if will_mix { "Mixing converted vocals" } else { "Saving converted vocals" }, Some(0.96)));
    let resampled = work.path().join("converted_resampled.wav");
    ffmpeg::run(&ffmpeg::resample_audio(&raw_out, &resampled, target_rate, target_ch), &log, cancel)
        .await
        .context("resampling converted vocals")?;

    let lib_owned = lib.clone();
    let job_owned = job.clone();
    let model_owned = model.clone();
    let secs = started.elapsed().as_secs_f64();

    let output = tokio::task::spawn_blocking(move || {
        save_converted(&lib_owned, &job_owned, &resampled, will_mix, &model_owned, engine_version, secs)
    })
    .await
    .context("saving converted vocals panicked")??;

    made(&output.asset);
    on(Progress::new("Done", Some(1.0)));
    tracing::info!(
        "converted vocals for {} ({}, mixed={}) with voice {:?} in {secs:.1} s",
        job.source_name,
        output.unit,
        output.mixed,
        job.voice_name
    );
    Ok(output)
}

/// Match `converted` loudness to `reference` (when both have measurable loudness), clamped to ±12 dB.
fn match_loudness(converted: &mut Sound, reference: &Sound) {
    if let (Some(src_lu), Some(dst_lu)) = (reference.loudness(), converted.loudness()) {
        let delta = (src_lu - dst_lu).clamp(-12.0, 12.0);
        converted.gain_db(delta);
    }
}

fn save_converted(
    lib: &Library,
    job: &VoiceConvertJob,
    resampled_vocals: &Path,
    will_mix: bool,
    model: &Path,
    engine_version: Option<String>,
    secs: f64,
) -> Result<ConvertedOutput> {
    let mut converted = Sound::read(resampled_vocals).context("reading resampled converted vocals")?;
    if converted.frames() == 0 {
        bail!("Converted vocals file is empty");
    }
    if job.match_vocal_level
        && let Ok(orig_vocals) = Sound::read(&job.vocals)
    {
        match_loudness(&mut converted, &orig_vocals);
    }
    if job.vocal_gain_db.is_finite() && job.vocal_gain_db.abs() > 0.01 {
        converted.gain_db(f64::from(job.vocal_gain_db.clamp(-18.0, 18.0)));
    }
    // Keep vocals themselves below −0.5 dBFS before mixing.
    let vpeak = converted.peak();
    if vpeak > 0.944 {
        converted.gain_db(20.0 * (0.944 / f64::from(vpeak)).log10());
    }

    // Resolve or create the target song asset.
    let mut asset = match &job.source_asset {
        Some(id) => lib.load(id)?,
        None => {
            let name = if job.source_name.trim().is_empty() {
                format!("Converted ({})", job.voice_name.trim())
            } else {
                format!("{} · {}", job.source_name.trim(), job.voice_name.trim())
            };
            lib.create(
                Have::Idea,
                Want::Music,
                &name,
                &format!("Voice converted with {}", job.voice_name.trim()),
                job.seed,
                vec![Step::Music],
            )?
        }
    };

    // Resolve the source song version WAV & provenance record so original song metadata (words, lyrics,
    // artist style, record link, ACE Music settings, licences) carries forward onto the converted version.
    let (from_label, source_wav, source_record) = if job.source_asset.is_some() {
        let found = asset.step(Step::Music).and_then(|step_rec| {
            let idx = job
                .source_unit
                .as_deref()
                .and_then(|u| step_rec.versions.iter().position(|v| version_unit(v).as_deref() == Some(u)))
                .or(job.source_version_index.filter(|&i| i < step_rec.versions.len()))
                .or(step_rec.current)?;
            let src_rel = step_rec.versions.get(idx)?;
            let src_wav = lib.abs(&asset, src_rel);
            let label = format!("v{}", step_rec.number(idx));
            let rec = super::music::origin_record(&src_wav);
            Some((Some(label), Some(src_wav), rec))
        });
        found.unwrap_or((None, None, None))
    } else {
        (None, None, None)
    };
    let carry = |k: &str| source_record.as_ref().map_or(serde_json::Value::Null, |r| r.settings[k].clone());

    let rel = lib.next_version_path(&asset, Step::Music, ".wav");
    let dest = lib.abs(&asset, &rel);
    let unit = version_unit(&rel).with_context(|| format!("unexpected music version path {}", rel.display()))?;

    let voice_label = if job.voice_name.trim().is_empty() { "target voice" } else { job.voice_name.trim() };
    let vocals_ref = FileRef::of(&job.vocals)?;
    let voice_ref_file = FileRef::of(&job.voice_ref)?;

    // Build final audio: mixed song (converted vocals + accompaniment) or vocals only.
    let (final_sound, mixed, acc_used_paths) = if will_mix {
        let inst_entry = job.accompaniment.iter().find(|(k, _, _)| k == "instrumental");
        let (acc_sound, used) = if let Some((_, _, p)) = inst_entry {
            (Sound::read(p).with_context(|| format!("reading instrumental {}", p.display()))?, vec![p.clone()])
        } else {
            let mut sounds = Vec::with_capacity(job.accompaniment.len());
            let mut paths = Vec::with_capacity(job.accompaniment.len());
            for (k, _, p) in &job.accompaniment {
                if k == "vocals" {
                    continue;
                }
                sounds.push(Sound::read(p).with_context(|| format!("reading accompaniment stem {}", p.display()))?);
                paths.push(p.clone());
            }
            if sounds.is_empty() {
                bail!("No accompaniment stems found to mix with converted vocals");
            }
            let refs: Vec<&Sound> = sounds.iter().collect();
            (Sound::mix(&refs)?, paths)
        };
        let mut mixed = Sound::mix(&[&converted, &acc_sound])?;
        let peak = mixed.peak();
        if peak > 0.944 {
            mixed.gain_db(20.0 * (0.944 / f64::from(peak)).log10());
        }
        (mixed, true, used)
    } else {
        (converted.clone(), false, Vec::new())
    };

    let from_ace = source_record.as_ref().is_some_and(|r| r.licences.iter().any(|l| l.component.starts_with("ACE Music")));
    let base_comment = if mixed {
        format!("Vocals converted to {voice_label} with SoulX-Singer SVC and remixed with accompaniment.")
    } else {
        format!("Vocals converted to {voice_label} with SoulX-Singer SVC.")
    };
    let comment = if from_ace { format!("AI-generated with ACE Music v1 Flash (acemusic.ai). {base_comment}") } else { base_comment };
    final_sound.write(&dest, 16, &voice_info(&asset.name, "audio.cpp · SoulX-Singer SVC", &comment))?;

    let mut settings = serde_json::json!({
        "tool": "voice_convert",
        "mixed": mixed,
        "voice_id": job.voice_id,
        "voice_name": voice_label,
        "voice_text": job.voice_text,
        "from": from_label,
        "from_unit": job.source_unit,
        "svc_steps": job.steps,
        "guidance": job.guidance,
        "pitch_shift": job.pitch_shift,
        "auto_pitch_shift": job.auto_pitch_shift,
        "match_vocal_level": job.match_vocal_level,
        "vocal_gain_db": job.vocal_gain_db,
        "svc_seed": job.seed,
        "instrumental": false,
        "seconds": final_sound.seconds(),
        "sample_rate": final_sound.rate,
        "channels": final_sound.channels,
        "svc_model": "SoulX-Singer-SVC",
        "package": model.file_name().map(|n| n.to_string_lossy().into_owned()),
    });
    // Carry original song metadata forward so Generated view, Versions, Records, and "Use these settings" keep it.
    for k in [
        "words",
        "lyrics",
        "seconds_asked",
        "language",
        "seed",
        "steps",
        "sampler",
        "loop_depth",
        "score",
        "music_model",
        "record",
        "style",
        "song_words",
        "joined",
        "model_set",
    ] {
        let val = carry(k);
        if !val.is_null() {
            settings[k] = val;
        }
    }
    let mut rec = Record::new("music", "audio.cpp audiocpp_cli", FileRef::of(&dest)?, &["soulx-singer-svc", "audio.cpp"], settings);
    if let Some(src_wav) = &source_wav {
        rec.inherit_licences(src_wav);
    }
    rec.inherit_licences(&job.vocals);
    rec.inherit_licences(&job.voice_ref);
    for p in &acc_used_paths {
        rec.inherit_licences(p);
    }
    rec.inputs.push(vocals_ref.clone());
    rec.inputs.push(voice_ref_file.clone());
    rec.engine_version = engine_version.clone();
    rec.models = vec![ModelFile { role: "svc".into(), file: model.display().to_string(), sha256: None }];
    rec.seconds = Some(secs);
    rec.write()?;

    // Attach `<unit>-stems/` with the converted vocals (+ copied accompaniment stems when mixed) so this version
    // stays ready for auditioning, custom remixing, or another conversion without re-separating.
    let asset_dir = lib.dir(&asset.id);
    let stems_dir = asset_dir.join(stems_dir_name(&unit));
    std::fs::create_dir_all(&stems_dir)?;
    let mut stem_entries = Vec::new();

    let v_rel = stem_rel_path(&unit, "vocals");
    let v_dest = asset_dir.join(&v_rel);
    converted.write(
        &v_dest,
        16,
        &voice_info(&format!("{} · Vocals ({voice_label})", asset.name.trim()), "audio.cpp · SoulX-Singer SVC", &comment),
    )?;
    let mut vrec = Record::new(
        "music",
        "audio.cpp audiocpp_cli",
        FileRef::of(&v_dest)?,
        &["soulx-singer-svc", "audio.cpp"],
        serde_json::json!({
            "tool": "voice_convert",
            "stem": "vocals",
            "stem_label": "Vocals",
            "voice_id": job.voice_id,
            "voice_name": voice_label,
            "steps": job.steps,
            "guidance": job.guidance,
            "pitch_shift": job.pitch_shift,
            "auto_pitch_shift": job.auto_pitch_shift,
            "seed": job.seed,
            "seconds": converted.seconds(),
            "sample_rate": converted.rate,
            "channels": converted.channels,
            "svc_model": "SoulX-Singer-SVC",
        }),
    );
    vrec.inherit_licences(&job.vocals);
    vrec.inherit_licences(&job.voice_ref);
    vrec.inputs.push(vocals_ref);
    vrec.inputs.push(voice_ref_file);
    vrec.engine_version = engine_version;
    vrec.models = vec![ModelFile { role: "svc".into(), file: model.display().to_string(), sha256: None }];
    vrec.seconds = Some(secs);
    vrec.write()?;
    stem_entries.push(StemEntry { key: "vocals".into(), label: "Vocals".into(), file: v_rel });

    if mixed {
        for (key, label, src_path) in &job.accompaniment {
            if key == "vocals" || !src_path.is_file() {
                continue;
            }
            let s_rel = stem_rel_path(&unit, key);
            let s_dest = asset_dir.join(&s_rel);
            std::fs::copy(src_path, &s_dest).with_context(|| format!("copying {key} stem into {}", s_dest.display()))?;
            let src_prov = Record::path_for(src_path);
            if src_prov.is_file()
                && let Ok(mut old_rec) = serde_json::from_str::<Record>(&std::fs::read_to_string(&src_prov).unwrap_or_default())
            {
                old_rec.output.path = s_dest.clone();
                old_rec.write().ok();
            }
            stem_entries.push(StemEntry { key: key.clone(), label: label.clone(), file: s_rel });
        }
    }

    let prev_overlap = job.source_unit.as_deref().and_then(|u| asset.stems.get(u)).map(|vs| vs.overlap).unwrap_or(0);
    lib.set_step(&mut asset, Step::Music, StepState::Done, Some(rel.clone()), None)?;
    let version_index = asset.step(Step::Music).and_then(|r| r.current).unwrap_or(0);
    lib.set_version_stems(&mut asset, &unit, VersionStems { overlap: prev_overlap, stems: stem_entries })?;

    Ok(ConvertedOutput { asset: asset.id, version_index, unit, file: dest, mixed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, secs: f64, hz: f64, amp: f32) -> Sound {
        let n = (secs * rate as f64) as usize;
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = amp * (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32;
            samples.extend_from_slice(&[s, s]);
        }
        Sound { rate, channels: 2, samples }
    }

    #[test]
    fn save_converted_mixes_and_attaches_stems() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let mut song = lib.create(Have::Idea, Want::Music, "Midnight Song", "synth pop", 1, vec![Step::Music]).unwrap();
        let m1 = lib.next_version_path(&song, Step::Music, ".wav");
        let m1_abs = lib.abs(&song, &m1);
        let full = sine(44_100, 1.0, 440.0, 0.25);
        full.write(&m1_abs, 16, &[]).unwrap();
        let orig_settings = serde_json::json!({
            "tool": "generate",
            "words": "dreamy synth pop ballad, 108 BPM",
            "lyrics": "[Verse]\nUnder midnight skies we sing",
            "instrumental": false,
            "seconds_asked": 60.0,
            "language": "en",
            "seed": 77,
            "steps": 15,
            "record": "rec-1",
            "style": "80s synthwave",
            "song_words": "dreamy ballad",
            "joined": "as_written",
        });
        Record::new("music", "audio.cpp audiocpp_cli", FileRef::of(&m1_abs).unwrap(), &["ace-music-v1-flash"], orig_settings)
            .write()
            .unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some(m1), None).unwrap();

        let stems_dir = lib.dir(&song.id).join("music-1-stems");
        std::fs::create_dir_all(&stems_dir).unwrap();
        let vocals = stems_dir.join("vocals.wav");
        let inst = stems_dir.join("instrumental.wav");
        sine(44_100, 1.0, 440.0, 0.2).write(&vocals, 16, &[]).unwrap();
        sine(44_100, 1.0, 220.0, 0.2).write(&inst, 16, &[]).unwrap();
        lib.set_version_stems(
            &mut song,
            "music-1",
            VersionStems {
                overlap: 4,
                stems: vec![
                    StemEntry { key: "vocals".into(), label: "Vocals".into(), file: "music-1-stems/vocals.wav".into() },
                    StemEntry { key: "instrumental".into(), label: "Instrumental".into(), file: "music-1-stems/instrumental.wav".into() },
                ],
            },
        )
        .unwrap();

        let voice_ref = dir.path().join("voice.wav");
        sine(24_000, 1.0, 330.0, 0.2).write(&voice_ref, 16, &[]).unwrap();
        let resampled = dir.path().join("converted_44k.wav");
        sine(44_100, 1.0, 520.0, 0.1).write(&resampled, 16, &[]).unwrap();

        let job = VoiceConvertJob {
            source_asset: Some(song.id.clone()),
            source_name: song.name.clone(),
            source_version_index: Some(0),
            source_unit: Some("music-1".into()),
            vocals: vocals.clone(),
            accompaniment: vec![("instrumental".into(), "Instrumental".into(), inst.clone())],
            voice_id: None,
            voice_name: "Velvet Alto".into(),
            voice_ref,
            voice_text: String::new(),
            mix_with_accompaniment: true,
            match_vocal_level: true,
            vocal_gain_db: 0.0,
            steps: 32,
            guidance: 3.0,
            pitch_shift: 0,
            auto_pitch_shift: false,
            seed: 2026,
            seconds: 1.0,
        };
        let out =
            save_converted(&lib, &job, &resampled, true, Path::new("/m/soulx-singer-svc-q8_0.gguf"), Some("test".into()), 2.0).unwrap();
        assert_eq!(out.asset, song.id);
        assert_eq!(out.unit, "music-2");
        assert!(out.mixed);
        assert!(out.file.is_file());
        let reloaded = lib.load(&song.id).unwrap();
        assert_eq!(reloaded.step(Step::Music).unwrap().versions.len(), 2);
        let vs = reloaded.stems.get("music-2").expect("new version has attached stems");
        assert_eq!(vs.stems.len(), 2);
        assert_eq!(vs.stems[0].key, "vocals");
        assert_eq!(vs.stems[1].key, "instrumental");
        assert!(lib.abs(&reloaded, &vs.stems[0].file).is_file());
        assert!(lib.abs(&reloaded, &vs.stems[1].file).is_file());

        // Original song metadata & ACE Music licence travel onto the converted version, and SVC settings don't clobber them.
        let conv_rec = Record::read(&out.file).expect("converted version provenance");
        assert_eq!(conv_rec.settings["tool"], "voice_convert");
        assert_eq!(conv_rec.settings["from"], "v1");
        assert_eq!(conv_rec.settings["from_unit"], "music-1");
        assert_eq!(conv_rec.settings["voice_name"], "Velvet Alto");
        assert_eq!(conv_rec.settings["instrumental"], false);
        assert_eq!(conv_rec.settings["words"], "dreamy synth pop ballad, 108 BPM");
        assert_eq!(conv_rec.settings["lyrics"], "[Verse]\nUnder midnight skies we sing");
        assert_eq!(conv_rec.settings["language"], "en");
        assert_eq!(conv_rec.settings["seed"], 77);
        assert_eq!(conv_rec.settings["steps"], 15);
        assert_eq!(conv_rec.settings["svc_seed"], 2026);
        assert_eq!(conv_rec.settings["svc_steps"], 32);
        assert_eq!(conv_rec.settings["record"], "rec-1");
        assert_eq!(conv_rec.settings["style"], "80s synthwave");
        assert_eq!(conv_rec.settings["song_words"], "dreamy ballad");
        assert!(conv_rec.licences.iter().any(|l| l.component.starts_with("ACE Music")));
        let restored = super::super::music::MusicJob::from_record(&conv_rec.settings).expect("MusicJob restored");
        assert_eq!(restored.own_words(), "dreamy ballad");
        assert_eq!(restored.lyrics, "[Verse]\nUnder midnight skies we sing");
        assert!(!restored.instrumental());
        assert_eq!(restored.seed, Some(77));
        assert_eq!(restored.steps, 15);
    }
}
