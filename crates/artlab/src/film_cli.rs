//! `artlab film …` (docs/video-studio.md#films): longer, cohesive multi-shot films with shared look,
//! pinned `@references`, start/end frame chaining, multi-track video/audio control, and final video rendering.

use std::path::PathBuf;
use std::sync::mpsc;

use anyhow::{Context, Result, bail, ensure};
use artlab_core::films::{ClipKind, FilmClip, FilmInfo, FilmRefKind, FrameSource, ShotGenMode, TrackKind};
use artlab_core::plan::Want;
use artlab_core::{Asset, Library};
use artlab_pipeline::{Event, FilmCodec, FilmQuality, RenderFilm, Runner, films as steps};
use clap::{Subcommand, ValueEnum};

use crate::cli::follow;

#[derive(Clone, Copy, ValueEnum)]
pub enum ModeArg {
    Text,
    Frames,
    Refs,
    Continue,
}

impl From<ModeArg> for ShotGenMode {
    fn from(m: ModeArg) -> Self {
        match m {
            ModeArg::Text => Self::Text,
            ModeArg::Frames => Self::Frames,
            ModeArg::Refs => Self::References,
            ModeArg::Continue => Self::Continue,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum TrackArg {
    Video,
    Audio,
}

impl From<TrackArg> for TrackKind {
    fn from(t: TrackArg) -> Self {
        match t {
            TrackArg::Video => Self::Video,
            TrackArg::Audio => Self::Audio,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum FormatArg {
    Mp4,
    H265,
    Webm,
}

impl From<FormatArg> for FilmCodec {
    fn from(f: FormatArg) -> Self {
        match f {
            FormatArg::Mp4 => Self::Mp4H264,
            FormatArg::H265 => Self::Mp4H265,
            FormatArg::Webm => Self::WebmVp9,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum QualityArg {
    Draft,
    Balanced,
    High,
}

impl From<QualityArg> for FilmQuality {
    fn from(q: QualityArg) -> Self {
        match q {
            QualityArg::Draft => Self::Draft,
            QualityArg::Balanced => Self::Balanced,
            QualityArg::High => Self::High,
        }
    }
}

#[derive(Subcommand)]
pub enum FilmCmd {
    /// Create a new film.
    New {
        title: String,
        #[arg(long, default_value = "")]
        look: String,
        #[arg(long, default_value = "16:9")]
        shape: String,
        #[arg(long, default_value_t = 480)]
        short: u32,
    },
    /// List films in the library.
    List,
    /// Show a film's look, @cast references, tracks and shots.
    Show { film: String },
    /// Plan a shot on the story track (`V1`).
    AddShot {
        film: String,
        prompt: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, value_enum, default_value_t = ModeArg::Text)]
        mode: ModeArg,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
        /// Start frame picture path, or "prev" to link the previous shot's last frame.
        #[arg(long)]
        start: Option<String>,
        /// End frame picture path, or "next" to link the next shot's first frame.
        #[arg(long)]
        end: Option<String>,
        #[arg(long, default_value = "")]
        speaker: String,
        #[arg(long, default_value = "English")]
        language: String,
        #[arg(long, default_value = "")]
        dialogue: String,
        #[arg(long, default_value = "")]
        sound: String,
        #[arg(long)]
        silent: bool,
        #[arg(long)]
        full: bool,
    },
    /// Pin a picture, video or sound file as a shared `@tag` reference on the film.
    PinRef {
        film: String,
        tag: String,
        file: PathBuf,
        #[arg(long)]
        name: Option<String>,
    },
    /// Add a video or audio track line to a film.
    AddTrack {
        film: String,
        #[arg(value_enum)]
        kind: TrackArg,
        #[arg(long)]
        name: Option<String>,
    },
    /// Rename a track on a film (by track id or code, e.g. a2 or A2).
    RenameTrack { film: String, track: String, name: String },
    /// Remove a non-story track and its clips from a film.
    RemoveTrack { film: String, track: String },
    /// Place an existing video, image or audio file onto a track.
    AddClip {
        film: String,
        track: String,
        file: PathBuf,
        #[arg(long, default_value_t = 0.0)]
        start: f64,
        #[arg(long, default_value_t = 5.0)]
        duration: f64,
        #[arg(long, default_value_t = 1.0)]
        volume: f32,
        #[arg(long)]
        name: Option<String>,
    },
    /// Generate one shot (by clip id or 1-based shot number) or all planned shots in sequence.
    Generate {
        film: String,
        /// Clip id (e.g. s11) or 1-based shot number; omit to generate all planned shots.
        shot: Option<String>,
    },
    /// Composite and render the film's tracks into a final video file.
    Render {
        film: String,
        /// Output file path (defaults to ~/Videos/<title>.<ext>).
        #[arg(long, short)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 768)]
        short: u32,
        #[arg(long, value_enum, default_value_t = FormatArg::Mp4)]
        format: FormatArg,
        #[arg(long, value_enum, default_value_t = QualityArg::Balanced)]
        quality: QualityArg,
        /// Target loudness in LUFS (e.g. -14); pass "keep" to keep track levels as set.
        #[arg(long, default_value = "-14")]
        loudness: String,
        /// Do not save a copy as a version on the film asset in the Gallery.
        #[arg(long)]
        no_gallery: bool,
    },
}

fn load_film(lib: &Library, id: &str, hidden: bool) -> Result<Asset> {
    let a = lib.load(id)?;
    ensure!(a.want == Want::Film, "\"{}\" isn't a film.", a.name);
    ensure!(hidden || !a.hidden, "Film \"{}\" is hidden (pass --hidden to work with it).", a.name);
    Ok(a)
}

pub fn run(runner: &Runner, rx: &mpsc::Receiver<Event>, cmd: FilmCmd, hidden: bool) -> Result<()> {
    let lib = runner.library();
    match cmd {
        FilmCmd::New { title, look, shape, short } => {
            let info = FilmInfo { look, shape, short: if short >= 700 { 768 } else { 480 }, ..Default::default() };
            let a = lib.create_film(&title, info)?;
            println!("{}  {}", a.id, a.name);
        }
        FilmCmd::List => {
            let films: Vec<Asset> = lib.list().into_iter().filter(|a| a.want == Want::Film && (hidden || !a.hidden)).collect();
            if films.is_empty() {
                println!("No films yet.");
                return Ok(());
            }
            for a in films {
                let info = a.film.unwrap_or_default();
                println!("{}  {}  ({} shots · {:.1} s · {})", a.id, a.name, info.story_shot_indices().len(), info.duration(), info.shape);
            }
        }
        FilmCmd::Show { film } => {
            let a = load_film(&lib, &film, hidden)?;
            let info = a.film.context("not a film")?;
            println!("{}  ({})", a.name, a.id);
            println!("  shape: {} · {} fps · working {}p", info.shape, info.fps, info.short);
            if !info.look.trim().is_empty() {
                println!("  look:  {}", info.look.trim());
            }
            if !info.cast.is_empty() {
                let refs: Vec<String> = info.cast.iter().map(|r| format!("@{} ({})", r.tag, r.name)).collect();
                println!("  cast:  {}", refs.join(", "));
            }
            println!("  tracks ({}):", info.tracks.len());
            for t in &info.tracks {
                let grp = t
                    .group_id
                    .as_deref()
                    .and_then(|gid| info.track_groups.iter().find(|g| g.id == gid))
                    .map(|g| format!("  group={}", g.name))
                    .unwrap_or_default();
                println!("    {} ({})  {}  vol={:.2}{grp}", t.code, t.id, t.name, t.volume);
            }
            println!("  clips ({}):", info.clips.len());
            for c in &info.clips {
                let grp = c.group_id.as_deref().map(|g| format!("  grp={g}")).unwrap_or_default();
                println!(
                    "    {}  [{}]  {:.1}s..{:.1}s  {}  ({}){grp}",
                    c.id,
                    c.track_id,
                    c.start,
                    c.end(),
                    c.name,
                    if c.is_planned() { format!("planned, {}", c.gen_mode.short()) } else { "ready".into() }
                );
            }
        }
        FilmCmd::AddShot { film, prompt, name, mode, seconds, start, end, speaker, language, dialogue, sound, silent, full } => {
            let a = load_film(&lib, &film, hidden)?;
            let (_, clip_id) = lib.change_film(&a.id, |f| {
                let id = f.add_planned_shot(mode.into(), name.as_deref(), &prompt, seconds);
                if let Some(c) = f.clips.iter_mut().find(|c| c.id == id) {
                    if let Some(s) = &start {
                        c.start_frame = Some(if s.eq_ignore_ascii_case("prev") {
                            FrameSource::PrevLast
                        } else {
                            let p = PathBuf::from(s);
                            let lbl = p.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "start".into());
                            FrameSource::File { path: p, label: lbl }
                        });
                    }
                    if let Some(e) = &end {
                        c.end_frame = Some(if e.eq_ignore_ascii_case("next") {
                            FrameSource::NextFirst
                        } else {
                            let p = PathBuf::from(e);
                            let lbl = p.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "end".into());
                            FrameSource::File { path: p, label: lbl }
                        });
                    }
                    c.speaker = speaker;
                    c.language = language;
                    c.dialogue = dialogue;
                    c.sound_prompt = sound;
                    c.silent = silent;
                    c.fast = !full;
                }
                Ok(id)
            })?;
            println!("{clip_id}");
        }
        FilmCmd::PinRef { film, tag, file, name } => {
            let a = load_film(&lib, &film, hidden)?;
            ensure!(file.is_file(), "Reference file not found: {}", file.display());
            let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let kind = if ["wav", "flac", "mp3", "ogg", "opus", "m4a"].contains(&ext.as_str()) {
                FilmRefKind::Audio
            } else if ["mp4", "mov", "webm", "mkv", "avi"].contains(&ext.as_str()) {
                FilmRefKind::Video
            } else {
                FilmRefKind::Picture
            };
            let label = name.unwrap_or_else(|| file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| tag.clone()));
            let (_, pinned) = lib.change_film(&a.id, |f| Ok(f.pin_ref(&tag, kind, &label, None, file)))?;
            println!("@{pinned}");
        }
        FilmCmd::AddTrack { film, kind, name } => {
            let a = load_film(&lib, &film, hidden)?;
            let (_, tid) = lib.change_film(&a.id, |f| Ok(f.add_track(kind.into(), name.as_deref())))?;
            println!("{tid}");
        }
        FilmCmd::RenameTrack { film, track, name } => {
            let a = load_film(&lib, &film, hidden)?;
            let (_, tid) = lib.change_film(&a.id, |f| {
                let tid = f
                    .tracks
                    .iter()
                    .find(|t| t.id.eq_ignore_ascii_case(&track) || t.code.eq_ignore_ascii_case(&track))
                    .map(|t| t.id.clone())
                    .with_context(|| format!("No track \"{track}\" on this film."))?;
                ensure!(f.rename_track(&tid, &name), "Track name cannot be empty.");
                Ok(tid)
            })?;
            println!("{tid}  {name}");
        }
        FilmCmd::RemoveTrack { film, track } => {
            let a = load_film(&lib, &film, hidden)?;
            let (_, tid) = lib.change_film(&a.id, |f| {
                let tid = f
                    .tracks
                    .iter()
                    .find(|t| t.id.eq_ignore_ascii_case(&track) || t.code.eq_ignore_ascii_case(&track))
                    .map(|t| t.id.clone())
                    .with_context(|| format!("No track \"{track}\" on this film."))?;
                ensure!(f.remove_track(&tid), "Cannot remove the primary story track ({tid}).");
                Ok(tid)
            })?;
            println!("removed {tid}");
        }
        FilmCmd::AddClip { film, track, file, start, duration, volume, name } => {
            let a = load_film(&lib, &film, hidden)?;
            ensure!(file.is_file(), "Clip file not found: {}", file.display());
            let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let kind = if ["wav", "flac", "mp3", "ogg", "opus", "m4a"].contains(&ext.as_str()) {
                ClipKind::Audio
            } else if ["png", "jpg", "jpeg", "webp"].contains(&ext.as_str()) {
                ClipKind::Picture
            } else {
                ClipKind::Shot
            };
            let cname = name.unwrap_or_else(|| file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Clip".into()));
            let (_, cid) = lib.change_film(&a.id, |f| {
                let tr = f
                    .tracks
                    .iter()
                    .find(|t| t.id.eq_ignore_ascii_case(&track) || t.code.eq_ignore_ascii_case(&track))
                    .with_context(|| format!("No track \"{track}\" on this film."))?;
                let tid = tr.id.clone();
                let is_video_track = tr.kind == TrackKind::Video;
                if kind == ClipKind::Shot && is_video_track {
                    let with_audio = artlab_pipeline::probe_video(&file).ok().is_none_or(|p| p.has_sound);
                    let (vid_id, _) = f.add_video_clip(tid, cname, start.max(0.0), duration.max(0.2), None, Some(file), with_audio);
                    if let Some(a) = f.clip_audio_partner_mut(&vid_id) {
                        a.volume = volume;
                    }
                    Ok(vid_id)
                } else {
                    let id = f.next_id("c");
                    f.clips.push(FilmClip {
                        id: id.clone(),
                        track_id: tid,
                        kind,
                        name: cname,
                        start: start.max(0.0),
                        duration: duration.max(0.2),
                        file: Some(file),
                        volume,
                        ..Default::default()
                    });
                    Ok(id)
                }
            })?;
            println!("{cid}");
        }
        FilmCmd::Generate { film, shot } => {
            let a = load_film(&lib, &film, hidden)?;
            let info = a.film.clone().context("not a film")?;
            let targets: Vec<String> = match shot {
                Some(s) => {
                    if let Ok(n) = s.parse::<usize>()
                        && n >= 1
                    {
                        let shots = info.story_shot_indices();
                        let idx = *shots.get(n - 1).with_context(|| format!("Shot {n} not found."))?;
                        vec![info.clips[idx].id.clone()]
                    } else {
                        vec![s]
                    }
                }
                None => info
                    .story_shot_indices()
                    .into_iter()
                    .filter(|&i| info.clips[i].is_planned())
                    .map(|i| info.clips[i].id.clone())
                    .collect(),
            };
            if targets.is_empty() {
                println!("No planned shots to generate.");
                return Ok(());
            }
            for cid in targets {
                let (asset, task) = runner.film_shot(&a.id, &cid)?;
                let ok = follow(rx, task);
                ensure!(ok, "shot {cid} failed");
                println!("{}  ({cid})", asset.id);
            }
        }
        FilmCmd::Render { film, out, short, format, quality, loudness, no_gallery } => {
            let a = load_film(&lib, &film, hidden)?;
            let codec: FilmCodec = format.into();
            let dest = out.unwrap_or_else(|| artlab_core::settings::videos_dir().join(steps::default_filename(&a, codec)));
            let lufs = if loudness.eq_ignore_ascii_case("keep") {
                None
            } else {
                match loudness.parse::<f64>() {
                    Ok(v) => Some(v),
                    Err(_) => bail!("Loudness must be a LUFS number (e.g. -14) or \"keep\"."),
                }
            };
            let spec = RenderFilm {
                output: Some(dest.clone()),
                keep_in_gallery: !no_gallery,
                short,
                codec,
                quality: quality.into(),
                loudness: lufs,
            };
            let task = runner.render_film(&a.id, spec)?;
            let ok = follow(rx, task);
            ensure!(ok, "film render failed");
            println!("{}", dest.display());
        }
    }
    Ok(())
}
