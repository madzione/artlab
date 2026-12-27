//! `artlab record …` (docs/music-studio.md#records): singles, EPs and albums of the Music studio.

use std::path::PathBuf;
use std::sync::mpsc;

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::Step;
use artlab_core::records::{self, Joined, RecordInfo, RecordKind, RecordSong, SongPlan};
use artlab_core::settings::SetModel;
use artlab_core::{Asset, Library};
use artlab_pipeline::music::clock;
use artlab_pipeline::records::{Lettering, Track, cover_job, folder_name, older_style, songs};
use artlab_pipeline::{Event, FileKind, Level, MusicBrief, RecordBrief, Runner, SaveRecord, WordsJob, WordsTask};
use clap::{Subcommand, ValueEnum};

use crate::cli::{ask_helper, follow, follow_all, media_file, set_recipe};

#[derive(Clone, Copy, ValueEnum)]
pub enum KindArg {
    Single,
    Ep,
    Album,
}

impl From<KindArg> for RecordKind {
    fn from(k: KindArg) -> Self {
        match k {
            KindArg::Single => Self::Single,
            KindArg::Ep => Self::Ep,
            KindArg::Album => Self::Album,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum JoinArg {
    /// The artist style, then the song's words.
    AsWritten,
    /// One description by the prompt helper, in which the song wins.
    Blended,
}

impl From<JoinArg> for Joined {
    fn from(j: JoinArg) -> Self {
        match j {
            JoinArg::AsWritten => Self::AsWritten,
            JoinArg::Blended => Self::Blended,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum VocalsArg {
    All,
    None,
    Mixed,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum LetteringArg {
    /// The title large at the top, the artist small at the bottom.
    Large,
    /// Both small at the bottom.
    Small,
    None,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum TypeArg {
    Flac,
    Wav,
    Opus,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum LoudnessArg {
    AsIs,
    /// Every song to −14 LUFS.
    Each,
    /// One change for all songs: quiet songs stay quieter.
    Whole,
}

#[derive(Subcommand)]
pub enum RecordCmd {
    /// Make a new, empty record. Without --style it starts with the style of the artist's latest record.
    New {
        title: String,
        #[arg(long, default_value = "")]
        artist: String,
        #[arg(long, value_enum, default_value = "album")]
        kind: KindArg,
        /// The one description every song of this record starts from.
        #[arg(long)]
        style: Option<String>,
        /// How the style and a song's own words become one description.
        #[arg(long, value_enum, default_value = "as-written")]
        join: JoinArg,
    },
    /// List the records.
    List,
    /// A record and its songs.
    Show { record: String },
    /// Change a record's title, artist, kind, style or how the style is joined with a song.
    Edit {
        record: String,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        artist: Option<String>,
        #[arg(long, value_enum)]
        kind: Option<KindArg>,
        #[arg(long)]
        style: Option<String>,
        #[arg(long, value_enum)]
        join: Option<JoinArg>,
    },
    /// Put songs of the Library on a record.
    Add {
        record: String,
        #[arg(required = true)]
        songs: Vec<String>,
    },
    /// Take a song off a record, by its place or its id. The song stays in the Library.
    Remove { record: String, song: String },
    /// Move the song at one place to another (places count from 1).
    Move { record: String, from: usize, to: usize },
    /// Make a song again with the record's style as it is now: a new version with the same words and lyrics.
    Again {
        record: String,
        /// Its place on the record, or its id.
        song: String,
    },
    /// The prompt helper thinks up new songs: names and wording (printed).
    Suggest {
        record: String,
        /// What the record is about.
        #[arg(default_value = "")]
        about: String,
        #[arg(long, default_value_t = 5)]
        count: u32,
        /// The length of each.
        #[arg(long, default_value_t = 150.0)]
        seconds: f32,
        #[arg(long, value_enum, default_value = "mixed")]
        vocals: VocalsArg,
        /// The lyrics' and names' language: a code such as en, de, ja, or auto.
        #[arg(long, default_value = "auto")]
        language: String,
        /// Put them on the record as planned songs (`artlab record make` makes them).
        #[arg(long)]
        plan: bool,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// Make the planned songs of a record; the helper writes the lyrics of sung ones first.
    Make {
        record: String,
        /// Only the song at this place.
        #[arg(long)]
        song: Option<usize>,
    },
    /// Draw covers with Qwen-Image 2.1, or take a picture. One in use already stays in use (`use-cover` picks another).
    Cover {
        record: String,
        /// What it shows (none: the prompt helper writes it from the record).
        #[arg(default_value = "")]
        shows: String,
        #[arg(long, value_enum, default_value = "large")]
        lettering: LetteringArg,
        #[arg(long, default_value_t = 1)]
        tries: u32,
        /// Standard steps instead of Fast.
        #[arg(long)]
        full: bool,
        /// 1024 or 2048.
        #[arg(long, default_value_t = 1024)]
        size: u32,
        #[arg(long)]
        seed: Option<u64>,
        /// Take this picture (a file, or an asset) instead; it is cropped to a square.
        #[arg(long, conflicts_with = "shows")]
        file: Option<String>,
    },
    /// Use another cover, by its number (as in cover 2: `picture-2.png`).
    UseCover { record: String, number: usize },
    /// Save the songs, numbered and tagged, with the cover and a playlist.
    Save {
        record: String,
        /// Where to (default: "Artist - Title" in your music folder).
        folder: Option<PathBuf>,
        #[arg(long = "type", value_enum, default_value = "flac")]
        kind: TypeArg,
        #[arg(long, value_enum, default_value = "whole")]
        loudness: LoudnessArg,
        /// Leave the names and the cover out of the files.
        #[arg(long)]
        no_names: bool,
        #[arg(long)]
        no_lyrics: bool,
    },
}

fn info(a: &Asset) -> Result<RecordInfo> {
    a.record.clone().with_context(|| format!("{} isn't a record", a.id))
}

/// The index of the song named by its place or its id.
fn place(info: &RecordInfo, s: &str) -> Result<usize> {
    if let Ok(n) = s.parse::<usize>() {
        ensure!((1..=info.songs.len()).contains(&n), "the record has {} songs", info.songs.len());
        return Ok(n - 1);
    }
    info.songs.iter().position(|x| x.id() == Some(s)).with_context(|| format!("{s} isn't on the record"))
}

fn show(lib: &Library, a: &Asset) -> Result<()> {
    let r = info(a)?;
    let tracks = songs(lib, a);
    let secs: f64 = tracks.iter().map(|t| t.seconds).sum();
    println!("{}  {} · {}{}", a.id, r.kind.label(), a.name, if r.artist.is_empty() { String::new() } else { format!(" · {}", r.artist) });
    if !r.style.is_empty() {
        println!("  style: {}", r.style);
    }
    if let Some(c) = a.current(Step::Picture) {
        println!("  cover: {}", lib.abs(a, c).display());
    }
    for t in &tracks {
        let Track { place, id, name, file, seconds, words, .. } = t;
        let state = match file {
            Some(f) if older_style(a, f) => format!("{}  older style", clock(*seconds)),
            Some(_) => clock(*seconds),
            None if id.is_some() => "no music yet".into(),
            None => format!("planned: {words}"),
        };
        println!("  {place:2}  {name}  {state}{}", id.as_ref().map(|i| format!("  {i}")).unwrap_or_default());
    }
    println!("  {} songs, {}", r.songs.len(), clock(secs));
    Ok(())
}

pub fn run(runner: &Runner, rx: &mpsc::Receiver<Event>, cmd: RecordCmd, hidden: bool) -> Result<()> {
    let lib = runner.library();
    match cmd {
        RecordCmd::New { title, artist, kind, style, join } => {
            let style = style.unwrap_or_else(|| {
                let all: Vec<Asset> = lib.list().into_iter().filter(|a| hidden || !a.hidden).collect();
                let last = records::latest_of(&all, &artist, None);
                if let Some(l) = last {
                    eprintln!("style taken from \"{}\"", l.name);
                }
                last.and_then(|a| a.record.as_ref()).map(|r| r.style.clone()).unwrap_or_default()
            });
            let info = RecordInfo { kind: kind.into(), artist: artist.trim().into(), style, joined: join.into(), songs: vec![] };
            println!("{}", lib.create_record(&title, info)?.id);
        }
        RecordCmd::List => {
            for a in lib.list().iter().filter(|a| hidden || !a.hidden) {
                if let Some(r) = &a.record {
                    println!("{}  {} · {} · {}  ({} songs)", a.id, r.kind.label(), a.name, r.artist, r.songs.len());
                }
            }
        }
        RecordCmd::Show { record } => show(&lib, &lib.load(&record)?)?,
        RecordCmd::Edit { record, title, artist, kind, style, join } => {
            let (mut a, ()) = lib.change_record(&record, |r| {
                r.artist = artist.map_or(r.artist.clone(), |a| a.trim().to_string());
                r.style = style.unwrap_or(r.style.clone());
                r.kind = kind.map_or(r.kind, Into::into);
                r.joined = join.map_or(r.joined, Into::into);
                Ok(())
            })?;
            if let Some(t) = title {
                lib.rename(&mut a, &t)?;
            }
            show(&lib, &a)?;
        }
        RecordCmd::Add { record, songs } => {
            for s in &songs {
                lib.add_song(&record, s)?;
            }
            show(&lib, &lib.load(&record)?)?;
        }
        RecordCmd::Remove { record, song } => {
            let (a, ()) = lib.change_record(&record, |r| {
                r.songs.remove(place(r, &song)?);
                Ok(())
            })?;
            show(&lib, &a)?;
        }
        RecordCmd::Move { record, from, to } => {
            ensure!(from > 0 && to > 0, "places count from 1");
            show(&lib, &lib.change_record(&record, |r| r.move_song(from - 1, to - 1))?.0)?;
        }
        RecordCmd::Again { record, song } => {
            let r = info(&lib.load(&record)?)?;
            let slot = &r.songs[place(&r, &song)?];
            let id = slot.id().context("that song is only planned: `artlab record make`")?;
            let (_, task) = runner.music_again(&record, id)?;
            ensure!(follow(rx, task), "making the song again failed");
        }
        RecordCmd::Suggest { record, about, count, seconds, vocals, language, plan, wording } => {
            let a = lib.load(&record)?;
            info(&a)?;
            let vocals = match vocals {
                VocalsArg::All => Some(true),
                VocalsArg::None => Some(false),
                VocalsArg::Mixed => None,
            };
            let job = WordsJob {
                task: WordsTask::TrackList,
                text: about,
                music: Some(MusicBrief {
                    vocals: vocals != Some(false),
                    seconds,
                    language: language.clone(),
                    lyrics: String::new(),
                    ..Default::default()
                }),
                record: Some(RecordBrief { count: count.clamp(1, 20), vocals, ..RecordBrief::of(&lib, &a) }),
                ..Default::default()
            };
            let w = ask_helper(runner, rx, job, wording.as_deref())?;
            let new: Vec<SongPlan> =
                w.songs.into_iter().take(count as usize).map(|s| SongPlan { seconds, language: language.clone(), ..s }).collect();
            for s in &new {
                println!("{}  ({})\n    {}", s.name, if s.vocals { "with vocals" } else { "instrumental" }, s.words);
            }
            eprintln!("{:.1} s", w.seconds);
            if plan {
                lib.change_record(&record, |r| {
                    r.songs.extend(new.into_iter().map(RecordSong::planned));
                    Ok(())
                })?;
            }
        }
        RecordCmd::Make { record, song } => {
            let a = lib.load(&record)?;
            let tracks = songs(&lib, &a);
            let wanted = |i: usize| song.is_none_or(|n| n == i + 1);
            let r = info(&a)?;
            let todo: Vec<usize> = (0..r.songs.len())
                .filter(|&i| wanted(i) && r.songs[i].plan.is_some() && !tracks.iter().any(|t| t.place == i + 1 && t.file.is_some()))
                .collect();
            ensure!(!todo.is_empty(), "no planned song without music there");
            let tasks = todo.iter().map(|&i| runner.music_planned(&record, i).map(|(_, t)| t)).collect::<Result<Vec<_>>>()?;
            follow_all(runner, rx, &tasks, "making a song failed")?;
            show(&lib, &lib.load(&record)?)?;
        }
        RecordCmd::Cover { record, shows, lettering, tries, full, size, seed, file } => {
            let a = lib.load(&record)?;
            let r = info(&a)?;
            if let Some(f) = file {
                let a = runner.add_cover(&record, &media_file(&lib, &f)?)?;
                println!("{}", lib.abs(&a, a.current(Step::Picture).context("no cover")?).display());
                return Ok(());
            }
            ensure!(size == 1024 || size == 2048, "--size 1024 or 2048");
            let shows = if shows.trim().is_empty() {
                let brief = Some(RecordBrief::of(&lib, &a));
                let w = ask_helper(runner, rx, WordsJob { task: WordsTask::Cover, record: brief, ..Default::default() }, None)?;
                println!("{}", w.text);
                w.text
            } else {
                shows
            };
            let recipe = set_recipe(&runner.settings(), SetModel::QwenImage, None)?;
            let lettering = match lettering {
                LetteringArg::Large => Lettering::LargeTop,
                LetteringArg::Small => Lettering::SmallBottom,
                LetteringArg::None => Lettering::None,
            };
            let tries = tries.clamp(1, 8);
            let mut job = cover_job(&shows, &a.name, &r.artist, lettering, size);
            (job.batch, job.seed, job.turbo) = (tries, seed, !full);
            job.steps = recipe.standard.steps.unwrap_or(job.steps);
            job.cfg_scale = recipe.standard.guidance.unwrap_or(job.cfg_scale);
            let (_, task) = runner.image(Some(&record), job)?;
            ensure!(follow(rx, task), "drawing the cover failed");
            let a = lib.load(&record)?;
            for v in a.step(Step::Picture).map(|s| s.versions.clone()).unwrap_or_default().iter().rev().take(tries as usize).rev() {
                println!("{}", lib.abs(&a, v).display());
            }
        }
        RecordCmd::UseCover { record, number } => {
            let mut a = lib.load(&record)?;
            info(&a)?;
            let covers = a.step(Step::Picture).context("no covers yet")?;
            let i = (0..covers.versions.len()).find(|i| covers.number(*i) == number).with_context(|| format!("no cover {number}"))?;
            lib.use_version(&mut a, Step::Picture, i)?;
            show(&lib, &a)?;
        }
        RecordCmd::Save { record, folder, kind, loudness, no_names, no_lyrics } => {
            let a = lib.load(&record)?;
            info(&a)?;
            let folder = match folder {
                Some(f) => std::path::absolute(f)?,
                None => artlab_core::settings::music_dir().join(folder_name(&a)),
            };
            let job = SaveRecord {
                folder: folder.clone(),
                kind: match kind {
                    TypeArg::Flac => FileKind::Flac,
                    TypeArg::Wav => FileKind::Wav,
                    TypeArg::Opus => FileKind::Opus,
                },
                level: match loudness {
                    LoudnessArg::AsIs => Level::AsIs,
                    LoudnessArg::Each => Level::Each,
                    LoudnessArg::Whole => Level::Whole,
                },
                names: !no_names,
                lyrics: !no_lyrics,
            };
            let left: Vec<String> = songs(&lib, &a).into_iter().filter(|t| t.file.is_none()).map(|t| t.name).collect();
            let task = runner.save_record(&record, job)?;
            ensure!(follow(rx, task), "saving the record failed");
            println!("{}", folder.display());
            if !left.is_empty() {
                eprintln!("left out, no music yet: {}", left.join(", "));
            }
        }
    }
    Ok(())
}

/// `music generate --record`: the job for a song on `record`.
pub fn for_record(lib: &Library, record: &str, blend: bool, job: artlab_pipeline::MusicJob) -> Result<artlab_pipeline::MusicJob> {
    let mut r = info(&lib.load(record)?)?;
    if r.style.trim().is_empty() {
        bail!("the record has no artist style yet: `artlab record edit {record} --style \"…\"`");
    }
    if blend {
        r.joined = Joined::Blended;
    }
    let song = job.words.clone();
    Ok(job.on_record(record, &r, &song))
}
