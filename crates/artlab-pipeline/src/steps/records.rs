//! Records of the Music studio (docs/music-studio.md#records): what is on one, the prompt of its cover, and saving it as a folder of
//! numbered, tagged songs with the cover and a playlist.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::plan::Step;
use artlab_core::sound::{self, Sound};
use artlab_core::{Asset, Library};
use artlab_engines::Progress;
use artlab_engines::process::Cancelled;
use artlab_engines::video::ffmpeg;
use tokio_util::sync::CancellationToken;

use super::On;
use super::image_studio::ImageJob;
use super::music::CEILING_DB;

/// The loudness songs are brought to (what streaming services play at).
pub const LUFS: f64 = -14.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileKind {
    #[default]
    Flac,
    Wav,
    Opus,
}

impl FileKind {
    pub const ALL: [FileKind; 3] = [Self::Flac, Self::Wav, Self::Opus];

    pub fn ext(self) -> &'static str {
        match self {
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Opus => "opus",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Flac => "FLAC",
            Self::Wav => "WAV",
            Self::Opus => "Opus",
        }
    }
}

/// What happens to the loudness when a record is saved. The files in the Library stay as they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Level {
    AsIs,
    /// Each song to [`LUFS`].
    Each,
    /// One change for all songs, so quiet ones stay quieter than loud ones.
    #[default]
    Whole,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SaveRecord {
    /// Made if it isn't there; files of the same names in it are replaced.
    pub folder: PathBuf,
    pub kind: FileKind,
    pub level: Level,
    /// Title, artist, record, song number and the cover in every song (WAV: without the cover).
    pub names: bool,
    /// The lyrics in every song that has some (not in WAV).
    pub lyrics: bool,
}

/// A song of a record as it is saved.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// Its place on the record, from 1.
    pub place: usize,
    pub id: Option<String>,
    pub name: String,
    /// The version in use; None while there is no music yet.
    pub file: Option<PathBuf>,
    pub seconds: f64,
    pub lyrics: String,
    pub words: String,
    /// Its own words, without the artist style.
    pub own: String,
}

/// The songs of a record in order, those without music included. Songs that are gone, and hidden ones while hidden assets
/// aren't shown, are left out.
pub fn songs(lib: &Library, record: &Asset) -> Vec<Track> {
    let slots = record.record.as_ref().map(|r| r.songs.clone()).unwrap_or_default();
    slots
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let place = i + 1;
            let Some(id) = &s.song else {
                let p = s.plan.clone()?;
                let (own, words) = (p.words.clone(), p.words);
                return Some(Track { place, id: None, name: p.name, file: None, seconds: 0.0, lyrics: p.lyrics, words, own });
            };
            let a = lib.load(id).ok().filter(|a| !a.hidden || record.hidden || lib.hides_new())?;
            let file = a.current(Step::Music).map(|rel| lib.abs(&a, rel)).filter(|f| f.is_file());
            let (settings, own) = super::music::own_words(lib, &a);
            let own = s.plan.as_ref().filter(|_| file.is_none()).map_or(own, |p| p.words.clone());
            Some(Track {
                place,
                id: Some(id.clone()),
                name: a.name.clone(),
                seconds: file.as_ref().and_then(|f| sound::seconds_of(f)).unwrap_or(0.0),
                file,
                lyrics: settings["lyrics"].as_str().unwrap_or("").to_string(),
                words: settings["words"].as_str().unwrap_or("").to_string(),
                own,
            })
        })
        .collect()
}

/// A name that every file system takes.
pub fn file_name(s: &str) -> String {
    let s: String = s.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { '-' } else { c }).collect();
    let s: String = s.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
    let s = s.trim_matches(['.', ' ']).to_string();
    if s.is_empty() { "untitled".into() } else { s }
}

/// "01 Neon Rain.flac".
pub fn track_file(t: &Track, kind: FileKind) -> String {
    numbered(t.place, &t.name, kind)
}

pub fn numbered(place: usize, name: &str, kind: FileKind) -> String {
    format!("{place:02} {}.{}", file_name(name), kind.ext())
}

/// "Vesper Array - Neon Litany".
pub fn folder_name(record: &Asset) -> String {
    let artist = record.record.as_ref().map(|r| r.artist.trim().to_string()).unwrap_or_default();
    file_name(&if artist.is_empty() { record.name.clone() } else { format!("{artist} - {}", record.name) })
}

/// How the title and the artist stand on a cover.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Lettering {
    None,
    #[default]
    LargeTop,
    SmallBottom,
    /// In the person's own words ("chalked on the wall behind").
    Own(String),
}

/// What Qwen-Image 2.1 is told to draw a cover: the person's words, and the lettering.
pub fn cover_prompt(shows: &str, title: &str, artist: &str, lettering: Lettering) -> String {
    let shows = shows.trim().trim_end_matches('.');
    let (title, artist) = (title.trim(), artist.trim());
    if lettering == Lettering::None || title.is_empty() {
        return format!("Album cover art, square. {shows}. No text, no lettering, no logos anywhere in the picture.");
    }
    let words = match (lettering, artist.is_empty()) {
        (Lettering::LargeTop, true) => format!("The title \"{title}\" stands in large bold letters across the top"),
        (Lettering::LargeTop, false) => format!(
            "The title \"{title}\" stands in large bold letters across the top, and the artist's name \"{artist}\" in small letters at the bottom"
        ),
        (Lettering::Own(how), true) => format!("The title \"{title}\" is written on it: {}", how.trim().trim_end_matches('.')),
        (Lettering::Own(how), false) => {
            format!("The title \"{title}\" and the artist's name \"{artist}\" are written on it: {}", how.trim().trim_end_matches('.'))
        }
        (_, true) => format!("The title \"{title}\" stands in small, widely spaced letters centred at the bottom"),
        (_, false) => format!(
            "The title \"{title}\" stands in small, widely spaced letters centred at the bottom, with the artist's name \"{artist}\" in smaller letters under it"
        ),
    };
    format!("Album cover art, square. {shows}. {words}. No other text.")
}

/// Generate's job for a cover, Fast; `size`: both sides.
pub fn cover_job(shows: &str, title: &str, artist: &str, lettering: Lettering, size: u32) -> ImageJob {
    ImageJob {
        prompt: cover_prompt(shows, title, artist, lettering),
        typed: shows.trim().to_string(),
        width: size,
        height: size,
        turbo: true,
        ..Default::default()
    }
}

/// One gain for all songs: the whole record to [`LUFS`], but no song's peak over the ceiling. `songs`: loudness, peak
/// (a factor of full scale) and seconds of each.
pub fn whole_gain(songs: &[(f64, f32, f64)]) -> f64 {
    let secs: f64 = songs.iter().map(|s| s.2).sum();
    let peak = songs.iter().fold(0.0f32, |m, s| m.max(s.1)) as f64;
    if secs <= 0.0 || peak <= 0.0 {
        return 0.0;
    }
    let power: f64 = songs.iter().map(|(l, _, s)| 10f64.powf(l / 10.0) * s).sum::<f64>() / secs;
    (LUFS - 10.0 * power.log10()).min(CEILING_DB - 20.0 * peak.log10())
}

/// Save a record: the songs that have music, numbered by their place, `cover.jpg` and a playlist. Returns the files.
pub async fn save(lib: &Library, record: &str, job: &SaveRecord, on: On<'_>, cancel: &CancellationToken) -> Result<Vec<PathBuf>> {
    let a = lib.load(record)?;
    let info = a.record.clone().with_context(|| format!("\"{}\" isn't a record", a.name))?;
    let all = songs(lib, &a);
    let of = info.songs.len();
    let tracks: Vec<(&Track, &PathBuf)> = all.iter().filter_map(|t| t.file.as_ref().map(|f| (t, f))).collect();
    ensure!(!tracks.is_empty(), "No song on this record has music yet.");
    ensure!(job.kind == FileKind::Wav || ffmpeg::available(), "FFmpeg is missing, which writes {} files.", job.kind.label());
    std::fs::create_dir_all(&job.folder).with_context(|| format!("making {}", job.folder.display()))?;
    let logs = lib.logs();
    std::fs::create_dir_all(&logs)?;
    let log = logs.join("save-record.log");
    let mut out = Vec::new();

    // The cover: a JPEG beside the songs, and in them.
    let cover = match a.current(Step::Picture).map(|rel| lib.abs(&a, rel)).filter(|p| p.is_file()) {
        Some(p) => {
            let img = artlab_geo::picture::open(&p).with_context(|| format!("reading {}", p.display()))?;
            let rgb = artlab_geo::brush::opaque(&img);
            let mut jpeg = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 92).encode_image(&rgb)?;
            let file = job.folder.join("cover.jpg");
            std::fs::write(&file, &jpeg).with_context(|| format!("writing {}", file.display()))?;
            out.push(file.clone());
            Some((file, jpeg, rgb.dimensions()))
        }
        None => None,
    };

    let steps = (tracks.len() * if job.level == Level::Whole { 2 } else { 1 }) as f32;
    let mut done = 0.0;
    let mut whole = 0.0;
    if job.level == Level::Whole {
        let mut measured = Vec::new();
        for (t, f) in &tracks {
            if cancel.is_cancelled() {
                return Err(Cancelled.into());
            }
            on(Progress::new(format!("Measuring {}", t.name), Some(done / steps)));
            let s = tokio::task::block_in_place(|| Sound::read(f).map(|s| (s.loudness(), s.peak(), s.seconds())))?;
            // A song that is silent has no say in it.
            if let (Some(l), p, secs) = s {
                measured.push((l, p, secs));
            }
            done += 1.0;
        }
        whole = whole_gain(&measured);
    }

    let mut list = format!("#EXTM3U\n#PLAYLIST:{}\n", a.name);
    for (t, src) in &tracks {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }
        on(Progress::new(format!("Writing {}", t.name), Some(done / steps)));
        let name = track_file(t, job.kind);
        let file = job.folder.join(&name);
        // Beside it, so that a song half written never has its name.
        let part = job.folder.join(format!(".artlab-{:02}.{}", t.place, job.kind.ext()));
        let levelled = job.folder.join(format!(".artlab-{:02}-level.wav", t.place));
        let tag_file = job.folder.join(format!(".artlab-{:02}.tags", t.place));
        let made = async {
            let comment = format!("AI-generated with ACE Music v1 Flash (acemusic.ai). {}", t.words.trim());
            let level = |s: &mut Sound| match job.level {
                Level::AsIs => {}
                Level::Each => {
                    s.normalize(LUFS, CEILING_DB);
                }
                Level::Whole => s.gain_db(whole),
            };
            if job.kind == FileKind::Wav {
                let mut tags = vec![("ICMT", comment)];
                if job.names {
                    tags.push(("INAM", t.name.clone()));
                    tags.push(("IART", info.artist.trim().to_string()));
                    tags.push(("IPRD", a.name.clone()));
                    tags.push(("ITRK", t.place.to_string()));
                    tags.retain(|(_, v)| !v.is_empty());
                }
                tokio::task::block_in_place(|| {
                    let mut s = Sound::read(src)?;
                    level(&mut s);
                    s.write(&part, 16, &tags)
                })?;
            } else {
                let from = if job.level == Level::AsIs {
                    src.to_path_buf()
                } else {
                    tokio::task::block_in_place(|| {
                        let mut s = Sound::read(src)?;
                        level(&mut s);
                        s.write(&levelled, 16, &[])
                    })?;
                    levelled.clone()
                };
                let mut tags: Vec<(String, String)> = vec![("comment".into(), comment)];
                if job.names {
                    let year = a.created.format("%Y").to_string();
                    tags.extend(
                        [
                            ("title", t.name.clone()),
                            ("artist", info.artist.trim().to_string()),
                            ("album_artist", info.artist.trim().to_string()),
                            ("album", a.name.clone()),
                            ("track", t.place.to_string()),
                            ("TRACKTOTAL", of.to_string()),
                            ("date", year),
                        ]
                        .into_iter()
                        .filter(|(_, v)| !v.is_empty())
                        .map(|(k, v)| (k.to_string(), v)),
                    );
                    if let Some((_, jpeg, size)) = cover.as_ref().filter(|_| job.kind == FileKind::Opus) {
                        tags.push(("METADATA_BLOCK_PICTURE".into(), ffmpeg::picture_tag(jpeg, *size)));
                    }
                }
                if job.lyrics && !t.lyrics.trim().is_empty() {
                    tags.push(("LYRICS".into(), t.lyrics.trim().to_string()));
                }
                std::fs::write(&tag_file, ffmpeg::tag_file(&tags))?;
                let picture = cover.as_ref().filter(|_| job.names).map(|c| c.0.as_path());
                ffmpeg::run(&ffmpeg::song(&from, &tag_file, picture, &part), &log, cancel).await?;
            }
            std::fs::rename(&part, &file).with_context(|| format!("writing {}", file.display()))
        }
        .await;
        for f in [&part, &levelled, &tag_file] {
            std::fs::remove_file(f).ok();
        }
        made?;
        let by = if info.artist.trim().is_empty() { String::new() } else { format!("{} - ", info.artist.trim()) };
        list.push_str(&format!("#EXTINF:{:.0},{by}{}\n{name}\n", t.seconds, t.name));
        out.push(file);
        done += 1.0;
    }
    let playlist = job.folder.join(format!("{}.m3u8", file_name(&a.name)));
    std::fs::write(&playlist, list).with_context(|| format!("writing {}", playlist.display()))?;
    out.push(playlist);
    tracing::info!("saved a record: {} songs", tracks.len());
    Ok(out)
}

/// Whether a song in use was made for `record` with another style than the record has now.
pub fn older_style(record: &Asset, song: &Path) -> bool {
    let Some(info) = &record.record else { return false };
    super::music::origin_record(song).is_some_and(|r| {
        r.settings["record"].as_str() == Some(record.id.as_str())
            && r.settings["style"].as_str().is_some_and(|s| s.trim() != info.style.trim())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::plan::{Have, Want};
    use artlab_core::records::{RecordInfo, RecordSong, SongPlan};
    use artlab_core::{
        StepState,
        provenance::{FileRef, Record},
    };

    fn tone(level: f32) -> Sound {
        let samples = (0..96_000).flat_map(|i| [level * (i as f32 * 0.13).sin(); 2]).collect();
        Sound { rate: 48_000, channels: 2, samples }
    }

    #[test]
    fn names_fit_every_file_system() {
        assert_eq!(file_name("  What: now?/then "), "What- now--then");
        assert_eq!(file_name("..."), "untitled");
        let t = Track {
            place: 3,
            id: None,
            name: "AC/DC night".into(),
            file: None,
            seconds: 0.0,
            lyrics: String::new(),
            words: String::new(),
            own: String::new(),
        };
        assert_eq!(track_file(&t, FileKind::Opus), "03 AC-DC night.opus");
    }

    #[test]
    fn one_gain_keeps_the_songs_apart_and_the_peaks_down() {
        // Equally long, −20 and −26 LUFS: the whole is −22 or so.
        let g = whole_gain(&[(-20.0, 0.1, 60.0), (-26.0, 0.05, 60.0)]);
        assert!((g - 8.04).abs() < 0.05, "{g}");
        let g = whole_gain(&[(-20.0, 0.8, 60.0), (-26.0, 0.05, 60.0)]);
        assert!((g - 0.94).abs() < 0.05, "the loudest peak goes to −1 dB at most: {g}");
        assert_eq!(whole_gain(&[]), 0.0);
    }

    #[test]
    fn the_cover_says_what_is_lettered() {
        let p = cover_prompt("A lone figure.", "Neon Litany", "Vesper Array", Lettering::LargeTop);
        assert!(p.contains("A lone figure. The title \"Neon Litany\"") && p.contains("\"Vesper Array\""), "{p}");
        assert!(!cover_prompt("x", "Neon Litany", "V", Lettering::None).contains("Neon"));
        assert!(!cover_prompt("x", "Neon Litany", " ", Lettering::SmallBottom).contains("artist"));
    }

    #[test]
    fn a_record_is_saved_with_tags_cover_and_playlist() {
        if !ffmpeg::available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let info = RecordInfo { artist: "Vesper Array".into(), style: "now".into(), ..Default::default() };
        let mut rec = lib.create_record("Neon/Litany", info).unwrap();
        let pic = lib.next_version_path(&rec, Step::Picture, ".png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([200, 80, 20])).save(lib.abs(&rec, &pic)).unwrap();
        lib.set_step(&mut rec, Step::Picture, StepState::Done, Some(pic), None).unwrap();
        for (name, level) in [("Neon Rain", 0.05), ("Glass = Choir; #1", 0.2)] {
            let mut a = lib.create(Have::Idea, Want::Music, name, "w", 1, vec![Step::Music]).unwrap();
            let rel = lib.next_version_path(&a, Step::Music, ".wav");
            let file = lib.abs(&a, &rel);
            tone(level).write(&file, 16, &[("INAM", "old name".into())]).unwrap();
            let settings = serde_json::json!({ "words": "a = b", "lyrics": "[Verse]\nDial tone; a chapel\nof wire", "record": rec.id, "style": "then" });
            Record::new("music", "test", FileRef::of(&file).unwrap(), &[], settings).write().unwrap();
            lib.set_step(&mut a, Step::Music, StepState::Done, Some(rel), None).unwrap();
            lib.add_song(&rec.id, &a.id).unwrap();
            assert!(older_style(&lib.load(&rec.id).unwrap(), &file));
        }
        lib.change_record(&rec.id, |r| {
            r.songs.insert(1, RecordSong::planned(SongPlan { name: "Later".into(), ..Default::default() }));
            Ok(())
        })
        .unwrap();
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let run = |kind, level| {
            let folder = dir.path().join(format!("out-{}", FileKind::ext(kind)));
            let job = SaveRecord { folder, kind, level, names: true, lyrics: true };
            let files = rt.block_on(rt.spawn({
                let (lib, id) = (lib.clone(), rec.id.clone());
                async move { save(&lib, &id, &job, &mut |_| {}, &CancellationToken::new()).await }
            }));
            files.unwrap().unwrap()
        };
        for kind in FileKind::ALL {
            let files = run(kind, Level::Whole);
            let names: Vec<_> = files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
            let e = kind.ext();
            assert_eq!(
                names,
                ["cover.jpg".to_string(), format!("01 Neon Rain.{e}"), format!("03 Glass = Choir; #1.{e}"), "Neon-Litany.m3u8".into()]
            );
            let left = std::fs::read_dir(files[0].parent().unwrap()).unwrap().count();
            assert_eq!(left, files.len(), "nothing else is left in the folder");
            let list = std::fs::read_to_string(&files[3]).unwrap();
            assert!(list.contains(&format!("#EXTINF:2,Vesper Array - Neon Rain\n01 Neon Rain.{e}\n")), "{list}");
            let v = ffmpeg::probe_json(&files[2]).unwrap();
            // Opus has its tags on the stream.
            let tags = if kind == FileKind::Opus { &v["streams"][0]["tags"] } else { &v["format"]["tags"] };
            let tag = |k: &str| {
                tags.as_object().unwrap().iter().find(|(x, _)| x.eq_ignore_ascii_case(k)).and_then(|(_, v)| v.as_str().map(String::from))
            };
            assert_eq!(tag("title").as_deref(), Some("Glass = Choir; #1"), "{v}");
            assert_eq!((tag("artist").as_deref(), tag("album").as_deref()), (Some("Vesper Array"), Some("Neon/Litany")), "{v}");
            assert!(tag("comment").unwrap().starts_with("AI-generated with ACE Music") && tag("comment").unwrap().ends_with("a = b"));
            if kind != FileKind::Wav {
                assert_eq!(tag("lyrics").as_deref(), Some("[Verse]\nDial tone; a chapel\nof wire"), "{v}");
                let picture = v["streams"].as_array().unwrap().iter().any(|s| s["disposition"]["attached_pic"] == 1);
                assert!(picture, "the cover is in the file: {v}");
            }
            assert!(tag("track").unwrap().starts_with('3'));
        }
        // One gain: the two stay as far apart as they were.
        let l = |n: &str| Sound::read(&dir.path().join("out-wav").join(n)).unwrap().loudness().unwrap();
        let apart = l("03 Glass = Choir; #1.wav") - l("01 Neon Rain.wav");
        assert!((apart - 12.04).abs() < 0.1, "{apart}");
        run(FileKind::Wav, Level::Each);
        assert!((l("01 Neon Rain.wav") - LUFS).abs() < 0.1 && (l("03 Glass = Choir; #1.wav") - LUFS).abs() < 0.1);
    }
}
