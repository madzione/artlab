//! Video › Edit (docs/video-studio.md#edit): a version again with one thing changed ("replace the fox with a wolf", "make it
//! autumn"), the rest as it is. MiniMax H3's Ref2VA reads the clip as `<Video 1>`, but only edits when asked in its own
//! editing form, six parts instead of the three Generate sends; the same wish in the three-part form gives a new scene.
//! artlab writes the form from the person's sentence, or takes the one the prompt helper wrote.
//!
//! The clip goes in at the size and the frame count H3 draws (17k + 5: the last frame held), and the result is cut back
//! to the clip's own length, so its sound can go back under it exactly.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use artlab_core::provenance::Record;
use artlab_core::{Asset, Library};
use artlab_engines::catalog::Resolved;
use artlab_engines::video::{self, Steer, VideoRequest, ffmpeg};
use tokio_util::sync::CancellationToken;

use super::On;
use super::video::{RefKind, VideoJob, engine, h3, keep, loras, model_files, shown_words, source, tag_references, work_dir};
use super::words::{WordsJob, WordsTask, video_edit_ask};

/// The parts of H3's editing form, in order.
const PARTS: [&str; 6] =
    ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"];
const DEFINITIONS: usize = 0;
const SUMMARY: usize = 1;
const RETENTION: usize = 2;
const DESCRIPTION: usize = 3;
const SOUNDSCAPE: usize = 4;
const MUSIC: usize = 5;

const EDITED_VERSION: &str = "The target video is an edited version of <Video 1>.";

/// The sound of an edited clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditSound {
    /// The clip's own, put back under the new picture as it is. H3 still hears it, so lips and steps keep to it.
    Keep,
    /// Made anew with the picture.
    New,
    /// The clip has none.
    None,
}

/// A prompt in H3's editing form.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EditForm([String; 6]);

impl EditForm {
    /// `text` in the editing form (with or without the bold marks a chat model likes), or None when it isn't.
    pub fn parse(text: &str) -> Option<Self> {
        let mut out = Self::default();
        let mut at = None;
        for line in text.lines() {
            let bare = line.trim_start_matches([' ', '*', '#']);
            let part = PARTS.iter().position(|p| {
                bare.get(..p.len()).is_some_and(|s| s.eq_ignore_ascii_case(p)) && bare[p.len()..].trim_start_matches('*').starts_with(':')
            });
            let text = match part {
                Some(i) => {
                    at = Some(i);
                    bare[PARTS[i].len()..].trim_start_matches(['*', ':'])
                }
                None => line,
            };
            let Some(i) = at else { continue };
            if !out.0[i].is_empty() && !text.trim().is_empty() {
                out.0[i].push('\n');
            }
            out.0[i].push_str(text.trim());
        }
        (!out.0[SUMMARY].is_empty() && !out.0[DESCRIPTION].is_empty()).then_some(out)
    }

    /// The form for an edit said in a sentence, with `pictures` reference pictures.
    fn from_sentence(edit: &str, pictures: usize) -> Self {
        let edit = edit.trim().trim_end_matches('.');
        let mut f = Self::default();
        f.0[DEFINITIONS] = "<Video 1> is the source video for the target video edit.".into();
        for n in 1..=pictures {
            f.0[DEFINITIONS].push_str(&format!("\n<Subject {n}> is what <Picture {n}> shows; its look comes from <Picture {n}>."));
        }
        f.0[SUMMARY] = format!("{EDITED_VERSION} The edit: {edit}. Everything the edit does not touch stays as it is in <Video 1>.");
        // An edit of the season, the light or the style is the whole picture's: "nothing else changes" kept the snow on
        // the trees when it was to be autumn (docs/video-studio.md#edit).
        f.0[RETENTION] = "<Video 1> (source video editing): partially_preserved - the composition, the camera movement, the framing and \
                          the timing of every movement stay exactly as in the source, and so does everything the edit does not touch; \
                          what the edit touches changes everywhere it is seen."
            .into();
        for n in 1..=pictures {
            f.0[RETENTION].push_str(&format!(
                "\n<Subject {n}> (from <Picture {n}>): attribute_transfer - its look is taken over as the edit says; its background and \
                 pose are not."
            ));
        }
        f.0[DESCRIPTION] = format!(
            "The target video shows the result of this edit from its first frame to its last: {edit}. [Shot 1] The same shot as <Video 1>, with the same composition, camera movement and timing, and with this edit carried \
             through the whole picture wherever it applies: {edit}. Whatever is new moves as what was there before and is lit by the \
             scene as it now is. What the edit does not touch is unchanged."
        );
        f
    }

    /// What has to be in the form whoever wrote it: the task's name, the source, the sound.
    fn complete(&mut self, sound: EditSound, sounds: &str, music: &str) {
        let tag = if sound == EditSound::Keep { "[video editing + audio reuse]" } else { "[video editing]" };
        let told = without_tag(&self.0[SUMMARY]);
        let told = if told.contains("edited version of <Video 1>") { told.to_string() } else { format!("{EDITED_VERSION} {told}") };
        self.0[SUMMARY] = format!("{tag} {told}");
        if !self.0[DEFINITIONS].contains("<Video 1>") {
            let rest = std::mem::take(&mut self.0[DEFINITIONS]);
            self.0[DEFINITIONS] = format!("<Video 1> is the source video for the target video edit.\n{rest}").trim().to_string();
        }
        let given = |own: &str, part: &str, fallback: &str| {
            [own, part].into_iter().map(str::trim).find(|s| !s.is_empty() && !s.contains("<Audio")).unwrap_or(fallback).to_string()
        };
        match sound {
            EditSound::Keep => {
                self.0[DEFINITIONS].push_str("\n<Audio 1> is the synchronized audio track of <Video 1> and is reused as it is.");
                self.0[RETENTION].push_str("\n<Audio 1> (audio reuse): fully_copy - the whole track stays, in time with the picture.");
                self.0[SOUNDSCAPE] = "the sound of <Audio 1>, unchanged.".into();
                self.0[MUSIC] = "as in <Audio 1>.".into();
            }
            EditSound::New => {
                self.0[SOUNDSCAPE] = given(sounds, &self.0[SOUNDSCAPE], "the natural sounds of what is seen, in time with the movement.");
                self.0[MUSIC] = given(music, &self.0[MUSIC], "none");
            }
            EditSound::None => {
                self.0[SOUNDSCAPE] = "none".into();
                self.0[MUSIC] = "none".into();
            }
        }
    }

    /// What `<Subject n>` is, in a few words ("the red fox"), from its definition.
    fn subject(&self, n: usize) -> Option<String> {
        let line =
            self.0[DEFINITIONS].lines().find_map(|l| l.trim().trim_start_matches(['-', ' ']).strip_prefix(&format!("<Subject {n}>")))?;
        let is = line.trim_start().strip_prefix("is ")?;
        let end = [",", ";", ". ", " in <", " from <", " whose ", " that ", " shown in "].iter().filter_map(|s| is.find(s)).min();
        let short = end.map_or(is, |e| &is[..e]).trim().trim_end_matches('.');
        (!short.is_empty() && !short.contains('<')).then(|| short.to_string())
    }

    /// `text` of this form without H3's tags.
    fn untagged(&self, text: &str) -> String {
        let mut out = text.replace("<Video 1>", "the source clip").replace("<Audio 1>", "the clip's sound");
        for n in 1..=video::MAX_REF_PICTURES + 3 {
            out = out
                .replace(&format!("<Subject {n}>"), &self.subject(n).unwrap_or_else(|| "the subject".into()))
                .replace(&format!("<Picture {n}>"), "the picture");
        }
        out
    }

    /// What changed, in plain words.
    pub fn told(&self) -> String {
        let s = without_tag(&self.0[SUMMARY]).replace(EDITED_VERSION, "");
        self.untagged(&s).split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// The edited clip in the three-part form every other tool reads (Upscale, Extend, the words shown): its
    /// references are no longer there, so no tags.
    pub fn as_plain_form(&self) -> String {
        let desc = self.untagged(&self.0[DESCRIPTION]).split_whitespace().collect::<Vec<_>>().join(" ");
        let mut out = format!("integrated_multimodal_description: {desc}");
        for i in [SOUNDSCAPE, MUSIC] {
            let t = self.0[i].trim();
            if !t.is_empty() && !t.contains("<Audio") && !t.eq_ignore_ascii_case("none") {
                out.push_str(&format!("\n{}: {}", PARTS[i], self.untagged(t)));
            }
        }
        out
    }
}

impl std::fmt::Display for EditForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (part, text)) in PARTS.iter().zip(&self.0).enumerate() {
            let gap = if matches!(i, DEFINITIONS | RETENTION) { "\n" } else { " " };
            write!(f, "{}{part}:{gap}{}", if i > 0 { "\n" } else { "" }, text.trim())?;
        }
        Ok(())
    }
}

/// A summary without its "[video editing]" mark.
fn without_tag(summary: &str) -> &str {
    let s = summary.trim();
    s.strip_prefix('[').and_then(|r| r.split_once(']')).map_or(s, |(_, rest)| rest.trim())
}

/// A prompt in the editing form as the three-part form the other tools read; any other prompt as it is.
pub fn plain(prompt: &str) -> String {
    EditForm::parse(prompt).map_or_else(|| prompt.to_string(), |f| f.as_plain_form())
}

/// What an Edit job sends to H3.
pub fn prompt(job: &VideoJob, sound: EditSound) -> String {
    let mut f = EditForm::parse(&job.words).unwrap_or_else(|| EditForm::from_sentence(&job.words, job.pictures.len()));
    f.complete(sound, &job.sound, &job.music);
    f.to_string()
}

/// The prompt helper's job for Edit: the wish, the clip's first, middle and last frame, the reference pictures by the
/// names the words call them, and what the clip was made from.
pub fn edit_words(
    lib: &Library,
    clip: &Path,
    idea: &str,
    pictures: &[(PathBuf, String)],
    new_sound: bool,
    sounds: &str,
    music: &str,
) -> Result<WordsJob> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tag = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let settings = Record::read(clip).map(|r| r.settings).unwrap_or_default();
    let work = lib.words_work();
    std::fs::create_dir_all(&work)?;
    let probe = ffmpeg::probe(clip)?;
    let mut shown = Vec::new();
    for (k, at) in [Some(0.0), Some(probe.seconds / 2.0), None].into_iter().enumerate() {
        let out = work.join(format!("edit-frame-{}-{tag}-{k}.png", std::process::id()));
        ffmpeg::run_now(&ffmpeg::frame(clip, at, &out)).context("reading the clip's frames")?;
        shown.push(out);
    }
    shown.extend(pictures.iter().take(4).map(|(p, _)| p.clone()));
    let names: Vec<String> = pictures.iter().map(|(_, n)| n.clone()).collect();
    let before = settings["prompt"].as_str().unwrap_or("");
    let text = video_edit_ask(idea, probe.seconds as f32, &names, new_sound, sounds, music, before);
    Ok(WordsJob { task: WordsTask::VideoEditWords, text, pictures: shown, ..Default::default() })
}

/// `@name` in an edit's words as `<Picture n>`, the pictures in order.
pub fn tag_pictures(words: &str, pictures: &[(PathBuf, String)]) -> String {
    let names: Vec<(String, RefKind)> = pictures.iter().map(|(_, n)| (n.clone(), RefKind::Picture)).collect();
    tag_references(words, &names)
}

pub(super) async fn run(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    job: &VideoJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let sd = engine(r)?;
    let files = h3(r, true, job.fast)?;
    let loras = loras(r, job)?;
    if job.words.trim().is_empty() {
        bail!("Say what should change.");
    }
    if let Some(p) = job.pictures.iter().find(|p| !p.is_file()) {
        bail!("The picture {} isn't there any more.", p.display());
    }
    let (src, from, src_settings) = source(lib, asset, job.from)?;
    let probe = {
        let p = src.clone();
        tokio::task::spawn_blocking(move || ffmpeg::probe(&p)).await??
    };
    video::editable(probe.width, probe.height, probe.frames, job.pictures.len() as u32)?;
    let size = video::edit_size(probe.width, probe.height, probe.frames, job.pictures.len() as u32, job.short);
    let frames = video::edit_frames(probe.frames);
    let sound = match (probe.has_sound, job.new_sound) {
        (_, true) => EditSound::New,
        (true, false) => EditSound::Keep,
        (false, false) => EditSound::None,
    };
    let prompt = prompt(job, sound);
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, artlab_core::plan::Step::Video, ".mp4");
    let work = work_dir(lib, asset, &rel);
    std::fs::create_dir_all(&work)?;
    let log = super::log_path(lib, asset, &rel);
    let made = async {
        on(artlab_engines::Progress::new("Reading the clip", Some(0.01)));
        // New sound is made from the words alone: H3 would go by the old one.
        let given = work.join("source");
        std::fs::create_dir_all(&given)?;
        ffmpeg::run(&ffmpeg::edit_source(&src, size.drawn, frames, &given), &log, cancel).await?;
        let heard = (sound == EditSound::Keep).then(|| work.join("source.wav"));
        if let Some(wav) = &heard {
            ffmpeg::run(&ffmpeg::edit_source_sound(&src, frames, wav), &log, cancel).await?;
        }
        let req = VideoRequest {
            prompt: prompt.clone(),
            width: size.drawn.0,
            height: size.drawn.1,
            frames,
            seed,
            steps: super::video::schedule(r, job).0,
            flow_shift: super::video::schedule(r, job).1,
            sigmas: super::video::schedule(r, job).2,
            loras: loras.clone(),
            steer: Steer::Edit {
                frames: given,
                sound: heard,
                pictures: artlab_geo::picture::upright_all(&job.pictures, &work, "picture")?,
            },
            hires: None,
            silent: sound == EditSound::None,
            preview: None,
        };
        video::check(&req)?;
        let tags = video::link_loras(&loras, &work.join("loras"))?;
        let raw = work.join("raw.avi");
        let inv = video::command(&sd, &files, &req, &raw, (!loras.is_empty()).then(|| work.join("loras")).as_deref(), &tags);
        video::run(&inv, video::Passes::One, &log, on, cancel).await?;
        if !raw.is_file() {
            bail!("stable-diffusion.cpp finished without writing the clip. See {}", log.display());
        }
        on(artlab_engines::Progress::new("Saving the video", Some(0.99)));
        let was = shown_words(&src_settings);
        let words = format!("{}{}Edit: {}", was, if was.is_empty() { "" } else { " " }, job.typed_words());
        let done = work.join("edited.mp4");
        let sound_of = (sound == EditSound::Keep).then_some(src.as_path());
        let inv = ffmpeg::edited(&raw, sound_of, size.kept, probe.frames, &done, &ffmpeg::metadata(&asset.name, &words));
        ffmpeg::run(&inv, &log, cancel).await?;
        let settings = serde_json::json!({
            "tool": "edit", "from": from, "job": VideoJob { seed: Some(seed), ..job.clone() },
            "prompt": prompt, "seed": seed, "steps": super::video::schedule(r, job).0, "fast": job.fast, "model_set": super::video::set_name(r), "drawn_at": [size.drawn.0, size.drawn.1],
            "sound_kept": sound == EditSound::Keep, "video_model": "MiniMax H3 Ref2VA",
        });
        let inputs = std::iter::once(src.clone()).chain(job.pictures.iter().cloned()).collect();
        let licences = ["minimax-h3", "stable-diffusion.cpp", "ffmpeg"];
        let models = model_files(&files, &loras);
        keep(lib, asset, &rel, &done, false, &words, settings, &licences, models, inputs, started, &log, cancel).await
    }
    .await;
    std::fs::remove_dir_all(&work).ok();
    made.map(|_| rel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VideoTool;

    fn job(words: &str) -> VideoJob {
        VideoJob { tool: VideoTool::Edit, words: words.into(), ..Default::default() }
    }

    const WRITTEN: &str = "**subject_definitions:**\n<Video 1> is the source video for the target video edit.\n<Subject 1> is the red fox in <Video 1>, replaced by a grey wolf.\nsummary: [video editing] The target video is an edited version of <Video 1>. <Subject 1> becomes a grey wolf.\nretention_analysis:\n<Video 1> (source video editing): fully_preserved - the forest.\n<Subject 1>: partially_preserved - its steps.\ndetailed_description: [Shot 1] As in <Video 1>, a grey wolf trots where <Subject 1> was.\noverall_soundscape: crunching snow\nnon_diegetic_music: none";

    #[test]
    fn a_sentence_becomes_h3s_editing_form() {
        let p = prompt(&job("replace the fox with a grey wolf."), EditSound::Keep);
        let f = EditForm::parse(&p).expect("it reads back");
        assert_eq!(f.to_string(), p);
        assert!(p.starts_with("subject_definitions:\n<Video 1> is the source video for the target video edit."), "{p}");
        assert!(p.contains("\nsummary: [video editing + audio reuse] The target video is an edited version of <Video 1>. The edit: replace the fox with a grey wolf. Everything the edit does not touch"), "{p}");
        assert!(p.contains("<Audio 1>") && p.contains("fully_copy"));
        let n = prompt(&VideoJob { sound: "wind".into(), pictures: vec!["/p/w.png".into()], ..job("use <Picture 1>") }, EditSound::New);
        assert!(n.contains("summary: [video editing] ") && n.contains("overall_soundscape: wind") && !n.contains("<Audio"), "{n}");
        assert!(n.contains("<Subject 1> is what <Picture 1> shows"));
        assert!(prompt(&job("x"), EditSound::None).ends_with("overall_soundscape: none\nnon_diegetic_music: none"));
    }

    #[test]
    fn the_helpers_form_is_kept_and_completed() {
        let p = prompt(&job(WRITTEN), EditSound::New);
        assert!(p.starts_with("subject_definitions:\n") && p.contains("overall_soundscape: crunching snow"), "{p}");
        assert!(p.contains("partially_preserved - its steps"));
        assert_eq!(p.matches("[video editing").count(), 1);
        let kept = prompt(&job(WRITTEN), EditSound::Keep);
        assert!(kept.contains("[video editing + audio reuse]") && !kept.contains("crunching snow"), "{kept}");
        // A summary that forgot to say what it is.
        let bare = prompt(&job("summary: A wolf.\ndetailed_description: [Shot 1] A wolf."), EditSound::New);
        assert!(bare.contains("<Video 1> is the source video") && bare.contains("edited version of <Video 1>. A wolf."), "{bare}");
        assert!(EditForm::parse("replace the fox").is_none());
    }

    #[test]
    fn other_tools_read_an_edit_without_its_tags() {
        let sent = prompt(&job(WRITTEN), EditSound::New);
        assert_eq!(
            plain(&sent),
            "integrated_multimodal_description: [Shot 1] As in the source clip, a grey wolf trots where the red fox was.\noverall_soundscape: crunching snow"
        );
        assert!(!plain(&prompt(&job("make it night"), EditSound::Keep)).contains('<'));
        assert_eq!(plain("integrated_multimodal_description: a fox"), "integrated_multimodal_description: a fox");
        assert_eq!(job(WRITTEN).typed_words(), "the red fox becomes a grey wolf.");
        // Extend goes on from what the edit shows.
        let next = VideoJob { words: "it howls".into(), ..Default::default() }.continuing(&sent);
        assert!(next.contains("So far: As in the source clip, a grey wolf") && !next.contains("<Subject"), "{next}");
        assert!(VideoJob::readable_prompt(&sent).ends_with("Sound: crunching snow"));
    }

    #[test]
    fn pictures_go_by_their_names() {
        let pics = vec![(PathBuf::from("/p/a.png"), "wolf".to_string()), ("/p/b.png".into(), "hat".into())];
        assert_eq!(tag_pictures("the fox becomes @wolf with @hat on", &pics), "the fox becomes <Picture 1> with <Picture 2> on");
    }
}
