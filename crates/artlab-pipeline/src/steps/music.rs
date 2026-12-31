//! The Music studio (docs/music-studio.md): music from words with ACE Music V1 Flash through audio.cpp, and Finish (trim,
//! fades, a seamless loop, even loudness). Every result is a Music version (`music-N.wav`) of a music asset, with a
//! record and a `LIST/INFO` chunk in the file that says it is AI-generated (as the model's licence encourages).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::records::{Joined, RecordInfo, SongPlan, join_words};
use artlab_core::settings::SetModel;
use artlab_core::sound::Sound;
use artlab_core::{Asset, Library, Settings, StepState};
use artlab_engines::audiocpp::{self, MusicRequest, Sampler};
use artlab_engines::catalog::Resolved;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use super::On;
use super::words::{self, MusicBrief, RecordBrief, WordsJob, WordsTask};

/// Peaks stay under this (dBFS) when Finish raises the loudness, as the engine's own limiter does.
pub const CEILING_DB: f64 = -1.0;

/// What a song made for a record adds to its job (docs/music-studio.md#records).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ForRecord {
    /// The record's asset.
    pub id: String,
    /// The artist style as it was when the song was asked for.
    pub style: String,
    /// The song's own words.
    pub song: String,
    pub joined: Joined,
}

/// One try of Generate.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicJob {
    /// The description of the music, as the engine reads it. Empty for a song on a record whose style and words the
    /// helper is still to blend.
    pub words: String,
    /// The record it is made for.
    pub record: Option<ForRecord>,
    /// The helper writes the lyrics first, from the words (a planned song with vocals).
    pub write_lyrics: bool,
    /// Lyrics with section labels; empty: instrumental.
    pub lyrics: String,
    pub seconds: f32,
    /// "auto", or a code of [`audiocpp::LANGUAGES`].
    pub language: String,
    /// None: a random one.
    pub seed: Option<u64>,
    pub steps: u32,
    pub sampler: Sampler,
    /// 1–3: how often the language model's core runs over each token (2 is the model's default).
    pub loop_depth: u32,
    /// Write an ABC score before the music tokens.
    pub score: bool,
    /// The ACE Music set to make it with (docs/setup-and-models.md#model-sets); None: the one in use.
    pub set: Option<String>,
}

impl Default for MusicJob {
    fn default() -> Self {
        Self {
            words: String::new(),
            record: None,
            write_lyrics: false,
            lyrics: String::new(),
            seconds: 30.0,
            language: "auto".into(),
            seed: None,
            steps: audiocpp::STEPS,
            sampler: Sampler::Ab3,
            loop_depth: audiocpp::LOOP_DEPTH,
            score: false,
            set: None,
        }
    }
}

impl MusicJob {
    pub fn instrumental(&self) -> bool {
        self.lyrics.trim().is_empty() && !self.write_lyrics
    }

    /// What the person wrote for this piece: on a record the song's own words.
    pub fn own_words(&self) -> &str {
        match &self.record {
            Some(r) if !r.song.trim().is_empty() => r.song.trim(),
            _ => self.words.trim(),
        }
    }

    /// Whether the helper joins the style and the words before the music is made.
    pub fn blends(&self) -> bool {
        self.words.trim().is_empty() && self.record.as_ref().is_some_and(|r| r.joined == Joined::Blended && !r.style.trim().is_empty())
    }

    /// Make it for `record` as the record is now: its style, joined with the song's words as the record says.
    pub fn on_record(mut self, record: &str, info: &RecordInfo, song: &str) -> Self {
        let r = ForRecord { id: record.into(), style: info.style.trim().into(), song: song.trim().into(), joined: info.joined };
        self.words = match r.joined {
            Joined::Blended if !r.style.is_empty() => String::new(),
            _ => join_words(&r.style, &r.song, !self.instrumental()),
        };
        self.record = Some(r);
        self
    }

    /// A planned song, for the record it is planned on.
    pub fn of_plan(p: &SongPlan, record: &str, info: &RecordInfo) -> Self {
        let job = Self {
            lyrics: if p.vocals { p.lyrics.clone() } else { String::new() },
            write_lyrics: p.vocals && p.lyrics.trim().is_empty(),
            seconds: p.seconds,
            language: p.language.clone(),
            ..Default::default()
        };
        job.on_record(record, info, &p.words)
    }

    fn request(&self, seed: u64) -> MusicRequest {
        MusicRequest {
            text: self.words.trim().to_string(),
            lyrics: self.lyrics.trim().to_string(),
            seconds: self.seconds,
            // Instrumental music has no lyric language ("zxx" is the model's own choice then).
            language: if self.instrumental() { "auto".into() } else { self.language.clone() },
            seed,
            steps: self.steps,
            sampler: self.sampler,
            loop_depth: self.loop_depth,
            score: self.score,
        }
    }

    /// A job with the settings recorded for a version (Use these settings, More like this).
    pub fn from_record(settings: &serde_json::Value) -> Option<Self> {
        let d = Self::default();
        Some(Self {
            words: settings["words"].as_str()?.to_string(),
            lyrics: settings["lyrics"].as_str().unwrap_or("").to_string(),
            seconds: settings["seconds_asked"].as_f64().map_or(d.seconds, |v| v as f32),
            language: settings["language"].as_str().unwrap_or("auto").to_string(),
            seed: settings["seed"].as_u64(),
            steps: settings["steps"].as_u64().map_or(d.steps, |v| v as u32),
            sampler: serde_json::from_value(settings["sampler"].clone()).unwrap_or_default(),
            loop_depth: settings["loop_depth"].as_u64().map_or(d.loop_depth, |v| v as u32),
            score: settings["score"].as_bool().unwrap_or(false),
            set: settings["model_set"].as_str().map(String::from),
            record: settings["record"].as_str().map(|id| ForRecord {
                id: id.to_string(),
                style: settings["style"].as_str().unwrap_or("").to_string(),
                song: settings["song_words"].as_str().unwrap_or("").to_string(),
                joined: serde_json::from_value(settings["joined"].clone()).unwrap_or_default(),
            }),
            write_lyrics: false,
        })
    }
}

/// Finish: what to do to a version, in this order: trim, loop, fades, loudness.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FinishMusic {
    /// Keep from … to … seconds.
    pub trim: Option<(f64, f64)>,
    /// Cross-fade the end into the start over this many seconds, so it loops without a seam.
    pub loop_xfade: Option<f64>,
    pub fade_in: f64,
    pub fade_out: f64,
    /// Integrated loudness to reach, in LUFS (peaks kept under [`CEILING_DB`]).
    pub loudness: Option<f64>,
}

impl FinishMusic {
    pub fn is_empty(&self) -> bool {
        self.trim.is_none() && self.loop_xfade.is_none() && self.fade_in <= 0.0 && self.fade_out <= 0.0 && self.loudness.is_none()
    }

    /// "trimmed 0:04–1:52 · loop (2 s) · −14 LUFS".
    pub fn describe(&self) -> String {
        let mut out = Vec::new();
        if let Some((a, b)) = self.trim {
            out.push(format!("trimmed {}–{}", clock(a), clock(b)));
        }
        if let Some(x) = self.loop_xfade {
            out.push(format!("seamless loop ({x:.1} s cross-fade)"));
        }
        if self.fade_in > 0.0 {
            out.push(format!("fade in {:.1} s", self.fade_in));
        }
        if self.fade_out > 0.0 {
            out.push(format!("fade out {:.1} s", self.fade_out));
        }
        if let Some(l) = self.loudness {
            out.push(format!("{l:.0} LUFS"));
        }
        out.join(" · ")
    }

    /// Apply to `s`; returns the loudness reached when it was set.
    pub fn apply(&self, s: &mut Sound) -> Result<Option<f64>> {
        if self.loop_xfade.is_some() && (self.fade_in > 0.0 || self.fade_out > 0.0) {
            bail!("a seamless loop can't fade in or out: it would dip where it starts again");
        }
        if let Some((a, b)) = self.trim {
            if (b - a).abs() < 0.5 {
                bail!("keep at least half a second");
            }
            *s = s.trim(a, b);
        }
        if let Some(x) = self.loop_xfade {
            *s = s.make_loop(x)?;
        }
        if self.fade_in > 0.0 {
            s.fade_in(self.fade_in.min(s.seconds() / 2.0));
        }
        if self.fade_out > 0.0 {
            s.fade_out(self.fade_out.min(s.seconds() / 2.0));
        }
        Ok(match self.loudness {
            Some(target) => s.normalize(target, CEILING_DB),
            None => None,
        })
    }
}

/// 83.4 → "1:23".
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// What a WAV says about itself (`LIST/INFO`): its name, what made it, and that it is AI-generated.
fn info(name: &str, words: &str) -> Vec<(&'static str, String)> {
    vec![
        ("INAM", name.to_string()),
        ("ISFT", format!("artlab {} · audio.cpp · ACE Music v1 Flash", env!("CARGO_PKG_VERSION"))),
        ("ICMT", format!("AI-generated with ACE Music v1 Flash (acemusic.ai). {}", words.trim())),
        ("ICRD", chrono::Local::now().format("%Y-%m-%d").to_string()),
    ]
}

/// Read the provenance record of `song_wav`, following `from_unit` (up to 4 hops) if an older
/// `voice_convert` version didn't carry forward `words`/`lyrics`/`style`.
pub fn origin_record(song_wav: &Path) -> Option<Record> {
    let mut cur = Record::read(song_wav)?;
    let mut cur_path = song_wav.to_path_buf();
    for _ in 0..4 {
        let has_origin = cur.settings["words"].as_str().is_some_and(|w| !w.trim().is_empty())
            || cur.settings["lyrics"].as_str().is_some_and(|l| !l.trim().is_empty());
        if has_origin || cur.settings["tool"].as_str() != Some("voice_convert") {
            return Some(cur);
        }
        let Some(unit) = cur.settings["from_unit"].as_str().filter(|u| artlab_core::Library::valid_id(u)) else {
            return Some(cur);
        };
        let Some(parent) = cur_path.parent() else { return Some(cur) };
        let next_path = parent.join(format!("{unit}.wav"));
        if next_path == cur_path {
            return Some(cur);
        }
        let Some(next) = Record::read(&next_path) else { return Some(cur) };
        cur = next;
        cur_path = next_path;
    }
    Some(cur)
}

/// The settings of a song's version in use, and the words that are its own (without an artist style).
pub fn own_words(lib: &Library, song: &Asset) -> (serde_json::Value, String) {
    let settings =
        song.current(Step::Music).and_then(|rel| origin_record(&lib.abs(song, rel))).map(|r| r.settings).unwrap_or(serde_json::Value::Null);
    let own = [&settings["song_words"], &settings["words"]].into_iter().find_map(|v| v.as_str().filter(|s| !s.trim().is_empty()));
    let own = own.unwrap_or(&song.description).to_string();
    (settings, own)
}

/// A blend already made in this run of artlab, so that several tries of a song share one: its style, song and wording.
#[derive(Default)]
pub struct LastBlend(Option<(WordsJob, String)>);

/// What the helper has to do before the music: join the artist style and the song, write the lyrics.
pub async fn prepare(
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &MusicJob,
    last: &mut LastBlend,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<MusicJob> {
    let mut job = job.clone();
    if let Some(on_record) = job.record.clone().filter(|_| job.blends()) {
        let brief = RecordBrief { style: on_record.style.clone(), ..Default::default() };
        let ask = WordsJob {
            task: WordsTask::Blend,
            text: on_record.song.clone(),
            music: Some(MusicBrief { vocals: !job.instrumental(), seconds: job.seconds, ..Default::default() }),
            record: Some(brief),
            instruction: s.helper_instructions.pick(artlab_core::wording::WordingTask::Blend, &[]).text(),
            ..Default::default()
        };
        job.words = match &last.0 {
            Some((asked, text)) if *asked == ask => text.clone(),
            _ => {
                let text = words::run(r, lib, &ask, on, cancel).await?.text;
                last.0 = Some((ask, text.clone()));
                text
            }
        };
    }
    if job.write_lyrics && job.lyrics.trim().is_empty() {
        let ask = WordsJob {
            task: WordsTask::Lyrics,
            text: job.words.clone(),
            music: Some(MusicBrief {
                vocals: true,
                seconds: job.seconds,
                language: job.language.clone(),
                lyrics: String::new(),
                ..Default::default()
            }),
            instruction: s.helper_instructions.pick(artlab_core::wording::WordingTask::Lyrics, &[]).text(),
            ..Default::default()
        };
        job.lyrics = words::run(r, lib, &ask, on, cancel).await?.text;
    }
    job.write_lyrics = false;
    Ok(job)
}

/// Make one try into `asset` (a music asset): a new Music version, which becomes the one in use.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    asset: &Asset,
    job: &MusicJob,
    expect: f64,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    if job.words.trim().is_empty() {
        bail!("Describe the music first.");
    }
    let r = &r.with_set(SetModel::AceMusic, job.set.as_deref());
    let model = r.ace_music().map_err(|missing| {
        anyhow::anyhow!("The Music studio needs ACE Music V1 Flash: {}. Set it in Setup › Music.", missing.join("; "))
    })?;
    if !r.audiocpp.is_file() {
        bail!("The Music studio needs audio.cpp: {} not found. Install it (with Vulkan) or set its path in Setup.", r.audiocpp.display());
    }
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, Step::Music, ".wav");
    let out = lib.abs(asset, &rel);
    let part = audiocpp::work_path(&out);
    let log = super::log_path(lib, asset, &rel);
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let req = job.request(seed);
    let made = audiocpp::run(&r.audiocpp, &model, &req, &part, s.music.threads, expect, &log, on, cancel).await;
    if let Err(e) = made {
        std::fs::remove_file(&part).ok();
        return Err(e);
    }
    // audio.cpp's file, again with what made it written inside.
    let sound = Sound::read(&part);
    std::fs::remove_file(&part).ok();
    let sound = sound?;
    sound.write(&out, 16, &info(&asset.name, &job.words))?;
    let secs = started.elapsed().as_secs_f64();
    let mut settings = serde_json::json!({
        "tool": "generate",
        "words": job.words.trim(), "lyrics": req.lyrics, "instrumental": job.instrumental(),
        "seconds_asked": job.seconds, "seconds": sound.seconds(),
        "language": req.language, "seed": seed, "steps": req.steps, "sampler": req.sampler, "loop_depth": req.loop_depth,
        "score": req.score, "sample_rate": sound.rate, "channels": sound.channels,
        "music_model": "ACE Music V1 Flash",
        "model_set": r.set(SetModel::AceMusic).name,
        "package": model.file_name().map(|n| n.to_string_lossy().into_owned()),
    });
    if let Some(r) = &job.record {
        settings["record"] = r.id.clone().into();
        settings["style"] = r.style.clone().into();
        settings["song_words"] = r.song.clone().into();
        settings["joined"] = serde_json::to_value(r.joined)?;
    }
    let mut rec = Record::new("music", "audio.cpp audiocpp_cli", FileRef::of(&out)?, &["ace-music-v1-flash", "audio.cpp"], settings);
    rec.engine_version = audiocpp::version(&r.audiocpp).map(|(v, _)| v);
    rec.models = vec![ModelFile { role: "music model".into(), file: model.display().to_string(), sha256: None }];
    rec.seconds = Some(secs);
    rec.write()?;
    let mut a = lib.load(&asset.id).unwrap_or_else(|_| asset.clone());
    lib.set_step(&mut a, Step::Music, StepState::Done, Some(rel.clone()), Some(secs))?;
    tracing::info!("made {:.0} s of music in {secs:.0} s", sound.seconds());
    Ok(rel)
}

/// Finish version `index` of a music asset: a new version made from it (trimmed, looped, faded, levelled), the one in
/// use from now on. A few hundred milliseconds; no GPU.
pub fn finish(lib: &Library, asset_id: &str, index: usize, f: &FinishMusic) -> Result<(Asset, PathBuf)> {
    if f.is_empty() {
        bail!("Pick something to do: trim, loop, fade or loudness.");
    }
    let mut asset = lib.load(asset_id)?;
    if asset.want != Want::Music {
        bail!("{} isn't music", asset.name);
    }
    let rec = asset.step(Step::Music).context("this music has no versions")?;
    if matches!(rec.state, StepState::Running | StepState::Queued) {
        bail!("Music is being made for it; wait for it to finish");
    }
    let src_rel = rec.versions.get(index).context("no such version")?.clone();
    let from = format!("v{}", rec.number(index));
    let src = lib.abs(&asset, &src_rel);
    let started = std::time::Instant::now();
    let mut sound = Sound::read(&src)?;
    let before = sound.loudness();
    let reached = f.apply(&mut sound)?;
    let rel = lib.next_version_path(&asset, Step::Music, ".wav");
    let out = lib.abs(&asset, &rel);
    let source = Record::read(&src);
    let carry = |k: &str| source.as_ref().map_or(serde_json::Value::Null, |r| r.settings[k].clone());
    let words = carry("words");
    sound.write(&out, 16, &info(&asset.name, words.as_str().unwrap_or("")))?;
    let mut settings = serde_json::json!({
        "tool": "finish", "from": from, "finish": f, "done": f.describe(),
        "loudness_before": before, "loudness": reached, "seconds": sound.seconds(),
        // What the music was made from, kept so Versions and "Use these settings" still know it.
        "words": words, "lyrics": carry("lyrics"), "instrumental": carry("instrumental"), "seconds_asked": carry("seconds_asked"),
        "language": carry("language"), "seed": carry("seed"), "steps": carry("steps"), "sampler": carry("sampler"),
        "loop_depth": carry("loop_depth"), "score": carry("score"),
    });
    for k in ["record", "style", "song_words", "joined", "model_set"] {
        if !carry(k).is_null() {
            settings[k] = carry(k);
        }
    }
    let mut rec = Record::new("music", "artlab", FileRef::of(&out)?, &["artlab-sound"], settings);
    rec.inherit_licences(&src);
    rec.inputs.push(FileRef::of(&src)?);
    let secs = started.elapsed().as_secs_f64();
    rec.seconds = Some(secs);
    rec.write()?;
    lib.set_step(&mut asset, Step::Music, StepState::Done, Some(rel.clone()), Some(secs))?;
    Ok((asset, rel))
}

/// The version of a music asset that `path` is (its index), when it is one.
pub fn version_of(lib: &Library, asset: &Asset, path: &Path) -> Option<usize> {
    asset.step(Step::Music)?.versions.iter().position(|v| lib.abs(asset, v) == path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(secs: f64) -> Sound {
        let rate = 8000;
        let samples = (0..(secs * rate as f64) as usize)
            .flat_map(|i| {
                let v = 0.3 * (i as f32 * 0.05).sin();
                [v, v]
            })
            .collect();
        Sound { rate, channels: 2, samples }
    }

    #[test]
    fn finish_in_order_and_refuses_a_faded_loop() {
        let f = FinishMusic { trim: Some((1.0, 9.0)), loop_xfade: Some(1.0), ..Default::default() };
        let mut s = tone(10.0);
        assert_eq!(f.apply(&mut s).unwrap(), None);
        assert!((s.seconds() - 7.0).abs() < 1e-3, "8 s kept, one of them cross-faded into the start: {}", s.seconds());
        assert_eq!(f.describe(), "trimmed 0:01–0:09 · seamless loop (1.0 s cross-fade)");
        let bad = FinishMusic { loop_xfade: Some(1.0), fade_out: 2.0, ..Default::default() };
        assert!(bad.apply(&mut tone(10.0)).is_err());
        let level = FinishMusic { loudness: Some(-16.0), fade_in: 0.5, ..Default::default() };
        let got = level.apply(&mut tone(10.0)).unwrap().unwrap();
        assert!((got + 16.0).abs() < 0.2, "{got}");
        assert!(FinishMusic::default().is_empty());
        assert_eq!(clock(83.4), "1:23");
    }

    #[test]
    fn a_song_for_a_record_starts_from_its_style() {
        let mut info = RecordInfo { style: "Dark synthwave".into(), ..Default::default() };
        let j = MusicJob::default().on_record("r", &info, "a slow ballad");
        assert_eq!(
            (j.words.as_str(), j.own_words(), j.blends()),
            ("Dark synthwave. a slow ballad. Instrumental, no vocals.", "a slow ballad", false)
        );
        info.joined = Joined::Blended;
        let j = MusicJob::default().on_record("r", &info, "a slow ballad");
        assert!(j.words.is_empty() && j.blends());
        info.style.clear();
        let j = MusicJob::default().on_record("r", &info, "a slow ballad");
        assert_eq!((j.words.as_str(), j.blends()), ("a slow ballad", false), "nothing to blend with");
        let p = SongPlan { words: "w".into(), vocals: true, seconds: 90.0, ..Default::default() };
        let j = MusicJob::of_plan(&p, "r", &info);
        assert!(j.write_lyrics && !j.instrumental() && j.seconds == 90.0);
        assert!(!MusicJob::of_plan(&SongPlan { lyrics: "la".into(), ..p }, "r", &info).write_lyrics);
    }

    #[test]
    fn finish_makes_a_version_with_a_record() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path()).with_trash(dir.path().join("trash"));
        let mut a = lib.create(artlab_core::Have::Idea, Want::Music, "a calm harp", "a calm harp", 1, vec![Step::Music]).unwrap();
        let rel = lib.next_version_path(&a, Step::Music, ".wav");
        assert_eq!(rel, PathBuf::from("music-1.wav"));
        let src = lib.abs(&a, &rel);
        tone(6.0).write(&src, 16, &info(&a.name, "a calm harp")).unwrap();
        let settings = serde_json::json!({ "tool": "generate", "words": "a calm harp", "lyrics": "", "seed": 5, "steps": 15 });
        Record::new("music", "audio.cpp audiocpp_cli", FileRef::of(&src).unwrap(), &["ace-music-v1-flash"], settings).write().unwrap();
        lib.set_step(&mut a, Step::Music, StepState::Done, Some(rel), None).unwrap();

        let f = FinishMusic { fade_out: 1.0, loudness: Some(-14.0), ..Default::default() };
        let (a, rel) = finish(&lib, &a.id, 0, &f).unwrap();
        assert_eq!(rel, PathBuf::from("music-2.wav"));
        assert_eq!(a.current(Step::Music), Some(rel.as_path()));
        let rec = Record::read(&lib.abs(&a, &rel)).unwrap();
        assert_eq!(rec.settings["tool"], "finish");
        assert_eq!(rec.settings["from"], "v1");
        assert_eq!(rec.settings["words"], "a calm harp", "the words travel on");
        assert!(rec.licences.iter().any(|l| l.component.starts_with("ACE Music")), "the model's licence travels on");
        assert_eq!(rec.inputs.len(), 1);
        let job = MusicJob::from_record(&rec.settings).unwrap();
        assert_eq!((job.words.as_str(), job.seed, job.steps), ("a calm harp", Some(5), 15));
        assert!(finish(&lib, &a.id, 0, &FinishMusic::default()).is_err(), "nothing to do");
    }

    #[test]
    fn origin_record_follows_legacy_voice_convert_from_unit() {
        let dir = tempfile::tempdir().unwrap();
        let m1 = dir.path().join("music-1.wav");
        let m2 = dir.path().join("music-2.wav");
        tone(1.0).write(&m1, 16, &[]).unwrap();
        tone(1.0).write(&m2, 16, &[]).unwrap();
        Record::new(
            "music",
            "audio.cpp audiocpp_cli",
            FileRef::of(&m1).unwrap(),
            &["ace-music-v1-flash"],
            serde_json::json!({
                "tool": "generate",
                "words": "acoustic folk ballad",
                "lyrics": "[Verse]\nOld roads lead home",
                "instrumental": false,
                "seed": 11,
                "steps": 15,
            }),
        )
        .write()
        .unwrap();
        Record::new(
            "music",
            "audio.cpp audiocpp_cli",
            FileRef::of(&m2).unwrap(),
            &["soulx-singer-svc"],
            serde_json::json!({
                "tool": "voice_convert",
                "voice_name": "Warm Alto",
                "from_unit": "music-1",
                "mixed": true,
            }),
        )
        .write()
        .unwrap();

        let orig = origin_record(&m2).expect("origin record resolved via from_unit");
        assert_eq!(orig.settings["words"], "acoustic folk ballad");
        assert_eq!(orig.settings["lyrics"], "[Verse]\nOld roads lead home");
        assert_eq!(orig.settings["instrumental"], false);
    }
}
