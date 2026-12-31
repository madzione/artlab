//! `artlab music voice …` and `artlab music convert …` (docs/music-studio.md#voice-conversion):
//! Voice designer (Qwen3-TTS 1.7B VoiceDesign), importing audio samples as reusable voices,
//! and singing voice conversion (SoulX-Singer SVC) on separated songs or isolated vocals.

use std::path::PathBuf;
use std::sync::mpsc;

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::{Step, Want};
use artlab_core::voices;
use artlab_pipeline::music::clock;
use artlab_pipeline::{
    DEFAULT_SAMPLE_TEXT, Event, EventKind, Runner, SVC_GUIDANCE, SVC_MAX_PITCH, SVC_MAX_REF_SECONDS, SVC_MIN_PITCH, SVC_STEPS,
    VOICE_REP_PENALTY, VOICE_TEMPERATURE, VOICE_TOP_K, VOICE_TOP_P, VoiceConvertJob, VoiceDesignJob, VoiceImportJob,
};
use clap::Subcommand;

use crate::cli::follow;

#[derive(Subcommand)]
#[command(after_help = "Music by ACE Music (https://acemusic.ai).")]
pub enum VoiceCmd {
    /// List saved voices (designed or imported audio samples).
    List,
    /// Design a custom reusable voice from a description (Qwen3-TTS 1.7B VoiceDesign, audio.cpp).
    Design {
        /// Voice description ("Warm husky female alto singer, expressive and clear").
        instruct: String,
        /// Voice name (derived from the description when omitted).
        #[arg(long, default_value = "")]
        name: String,
        /// Sample phrase spoken in the designed voice.
        #[arg(long, default_value = DEFAULT_SAMPLE_TEXT)]
        text: String,
        /// Language code (en, de, fr, es, it, pt, ru, zh, ja, ko, or auto).
        #[arg(long, default_value = "auto")]
        language: String,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = VOICE_TEMPERATURE)]
        temperature: f32,
        #[arg(long, default_value_t = VOICE_TOP_K)]
        top_k: u32,
        #[arg(long, default_value_t = VOICE_TOP_P)]
        top_p: f32,
        #[arg(long, default_value_t = VOICE_REP_PENALTY)]
        repetition_penalty: f32,
    },
    /// Import an existing audio file (or a separated song's vocals stem) as a reusable voice.
    Import {
        /// Audio/video file on disk, or a separated song asset id in the Library.
        source: String,
        /// Voice name (default: file or song name).
        #[arg(long, default_value = "")]
        name: String,
        /// Optional transcript / sample text for this voice.
        #[arg(long, default_value = "")]
        text: String,
        /// Optional notes / description.
        #[arg(long, default_value = "")]
        notes: String,
        /// Song version when importing a song's separated vocals stem (default: current version).
        #[arg(long)]
        version: Option<usize>,
        /// Maximum reference duration in seconds (default 25 s; SoulX-Singer's Whisper window is 30 s).
        #[arg(long, default_value_t = SVC_MAX_REF_SECONDS)]
        max_seconds: f64,
    },
    /// Rename a saved voice.
    Rename {
        /// Voice id or exact name.
        voice: String,
        name: String,
    },
    /// Move a saved voice to the trash.
    Delete {
        /// Voice id or exact name.
        voice: String,
    },
}

fn random_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(2026, |d| (d.as_nanos() as u64) & 0xFFFF_FFFF)
}

fn follow_voice(rx: &mpsc::Receiver<Event>, task: u64) -> Result<Option<String>> {
    let mut made: Option<String> = None;
    let mut last_phase = String::new();
    while let Ok(ev) = rx.recv() {
        if ev.task != task {
            continue;
        }
        match ev.kind {
            EventKind::Progress(p) => {
                if p.phase != last_phase {
                    eprintln!("  {}", p.phase);
                    last_phase = p.phase;
                }
            }
            EventKind::VoiceMade(id) => made = Some(id),
            EventKind::Finished => return Ok(made),
            EventKind::Failed(msg) => bail!("{msg}"),
            EventKind::Cancelled => bail!("cancelled"),
            _ => {}
        }
    }
    bail!("runner disconnected before task finished")
}

pub fn run_voice(cmd: VoiceCmd, runner: &Runner, rx: &mpsc::Receiver<Event>, show_hidden: bool) -> Result<()> {
    let lib = runner.library();
    match cmd {
        VoiceCmd::List => {
            let all = runner.list_voices(show_hidden);
            if all.is_empty() {
                println!(
                    "No saved voices yet. Design one with `artlab music voice design \"…\"` or import a sample with `artlab music voice import <file>`."
                );
                return Ok(());
            }
            for (v, wav) in all {
                let kind = if v.is_designed() { "designed" } else { "sample" };
                let hid = if v.hidden { " [hidden]" } else { "" };
                println!("{}  {}  ({kind}, {:.1} s){hid}  {}", v.id, v.name, v.seconds, wav.display());
            }
        }
        VoiceCmd::Design { instruct, name, text, language, seed, temperature, top_k, top_p, repetition_penalty } => {
            let job = VoiceDesignJob {
                name,
                instruct,
                text,
                language,
                seed: seed.unwrap_or_else(random_seed),
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                overwrite_id: None,
            };
            let task = runner.design_voice(job)?;
            let id = follow_voice(rx, task)?.context("voice design completed without saving a voice")?;
            let (prof, wav) = voices::resolve(&lib, &id, true)?;
            println!("{}  {}  ({:.1} s)  {}", prof.id, prof.name, prof.seconds, wav.display());
        }
        VoiceCmd::Import { source, name, text, notes, version, max_seconds } => {
            let p = PathBuf::from(&source);
            let (src_path, from_asset, from_unit, default_name) = if p.is_file() {
                let abs = std::path::absolute(&p)?;
                let n = abs.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "Voice".into());
                (abs, None, None, n)
            } else {
                let a = lib.load(&source).with_context(|| format!("{source} is neither an audio file nor a song in the Library"))?;
                ensure!(a.want == Want::Music, "{source} is not a song");
                ensure!(show_hidden || !a.hidden, "{source} is hidden (pass --hidden)");
                let rec = a.step(Step::Music).context("song has no music yet")?;
                let idx = match version {
                    Some(n) => rec
                        .versions
                        .iter()
                        .enumerate()
                        .find(|(i, _)| rec.number(*i) == n)
                        .map(|(i, _)| i)
                        .with_context(|| format!("{source} has no version v{n}"))?,
                    None => rec.current.context("song has no current version")?,
                };
                let st = a
                    .stems_status_for(idx)
                    .with_context(|| format!("{source} has no separated stems yet; run `artlab music separate {source}` first"))?;
                let vs = a.stems.get(st.unit()).context("missing stem entries")?;
                let v = vs.stems.iter().find(|e| e.key == "vocals").context("song has no vocals stem")?;
                let vp = lib.abs(&a, &v.file);
                ensure!(vp.is_file(), "vocals stem missing on disk: {}", vp.display());
                (vp, Some(a.id.clone()), Some(st.unit().to_string()), format!("{} vocals", a.name))
            };
            let job = VoiceImportJob {
                name: if name.trim().is_empty() { default_name } else { name },
                source: src_path,
                text,
                notes,
                from_asset,
                from_unit,
                max_seconds: (max_seconds > 0.0).then_some(max_seconds),
            };
            let task = runner.import_voice(job)?;
            let id = follow_voice(rx, task)?.context("voice import completed without saving a voice")?;
            let (prof, wav) = voices::resolve(&lib, &id, true)?;
            println!("{}  {}  ({:.1} s)  {}", prof.id, prof.name, prof.seconds, wav.display());
        }
        VoiceCmd::Rename { voice, name } => {
            let (prof, _) = voices::resolve(&lib, &voice, show_hidden)?;
            let updated = runner.rename_voice(&prof.id, &name)?;
            println!("{}  {}", updated.id, updated.name);
        }
        VoiceCmd::Delete { voice } => {
            let (prof, _) = voices::resolve(&lib, &voice, show_hidden)?;
            runner.delete_voice(&prof.id)?;
            println!("Moved voice {} ({}) to trash.", prof.id, prof.name);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_convert(
    runner: &Runner,
    rx: &mpsc::Receiver<Event>,
    show_hidden: bool,
    song: String,
    voice: String,
    version: Option<usize>,
    vocals_only: bool,
    pitch_shift: i32,
    auto_pitch_shift: bool,
    vocal_gain_db: f32,
    no_match_level: bool,
    steps: u32,
    guidance: f32,
    seed: Option<u64>,
    voice_text: String,
) -> Result<()> {
    let lib = runner.library();

    // Resolve target voice: saved voice id/name OR audio file path OR separated song vocals.
    let vpath = PathBuf::from(&voice);
    let (voice_id, voice_name, voice_ref, vtext) = if vpath.is_file() {
        let abs = std::path::absolute(&vpath)?;
        let n = abs.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "sample".into());
        (None, n, abs, voice_text)
    } else if let Ok((prof, wav)) = voices::resolve(&lib, &voice, show_hidden) {
        let t = if voice_text.trim().is_empty() { prof.text } else { voice_text };
        (Some(prof.id), prof.name, wav, t)
    } else {
        bail!("Target voice {voice:?} is neither a saved voice nor an audio file on disk. List voices with `artlab music voice list`.");
    };

    // Resolve source vocals + optional accompaniment stems.
    let spath = PathBuf::from(&song);
    let (source_asset, source_name, source_version_index, source_unit, vocals, accompaniment) = if spath.is_file() {
        let abs = std::path::absolute(&spath)?;
        let n = abs.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "vocals".into());
        (None, n, None, None, abs, Vec::new())
    } else {
        let a = lib.load(&song).with_context(|| format!("{song} is neither a sound file nor music of the Library"))?;
        ensure!(a.want == Want::Music, "{song} isn't music");
        ensure!(show_hidden || !a.hidden, "{song} is hidden (pass --hidden)");
        let rec = a.step(Step::Music).context("song has no music yet")?;
        let idx = match version {
            Some(n) => rec
                .versions
                .iter()
                .enumerate()
                .find(|(i, _)| rec.number(*i) == n)
                .map(|(i, _)| i)
                .with_context(|| format!("{song} has no version v{n}"))?,
            None => rec.current.context("song has no current version")?,
        };
        let st = a
            .stems_status_for(idx)
            .with_context(|| format!("{song} has no separated stems yet; run `artlab music separate {song}` first"))?;
        let unit = st.unit().to_string();
        let vs = a.stems.get(&unit).context("missing separated stems record")?;
        let mut vocals = None;
        let mut acc = Vec::new();
        for e in &vs.stems {
            let p = lib.abs(&a, &e.file);
            if !p.is_file() {
                continue;
            }
            if e.key == "vocals" {
                vocals = Some(p);
            } else {
                acc.push((e.key.clone(), e.label.clone(), p));
            }
        }
        let vocals =
            vocals.with_context(|| format!("{song} ({unit}) has no vocals stem; run `artlab music separate {song}` with vocals"))?;
        (Some(a.id), a.name, Some(idx), Some(unit), vocals, acc)
    };

    let mix_with_accompaniment = !vocals_only && !accompaniment.is_empty();
    let seconds = artlab_core::sound::seconds_of(&vocals).unwrap_or(0.0);
    let job = VoiceConvertJob {
        source_asset: source_asset.clone(),
        source_name,
        source_version_index,
        source_unit,
        vocals,
        accompaniment,
        voice_id,
        voice_name,
        voice_ref,
        voice_text: vtext,
        mix_with_accompaniment,
        match_vocal_level: !no_match_level,
        vocal_gain_db,
        steps: steps.clamp(1, SVC_STEPS * 4),
        guidance: if guidance.is_finite() { guidance.max(0.0) } else { SVC_GUIDANCE },
        pitch_shift: pitch_shift.clamp(SVC_MIN_PITCH, SVC_MAX_PITCH),
        auto_pitch_shift,
        seed: seed.unwrap_or_else(random_seed),
        seconds,
    };
    let task = runner.convert_voice(job)?;
    ensure!(follow(rx, task), "voice conversion failed");

    if let Some(id) = source_asset {
        let a = lib.load(&id)?;
        let rel = a.current(Step::Music).context("no converted music version")?;
        let p = lib.abs(&a, rel);
        let len = artlab_core::sound::seconds_of(&p).map(clock).unwrap_or_default();
        println!("{}  {}  {len}", a.id, p.display());
    } else {
        println!("Converted vocals saved to Library.");
    }
    Ok(())
}
