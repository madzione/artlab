//! The prompt helper (docs/prompt-helper.md: Gemma 4 12B Heretic) in the studios' panels: "Improve wording" under
//! Image › Generate's description and Edit's, Inpaint's and Compose's sentences, "Describe a picture" in Generate, and in
//! Music › Generate "Improve wording" and "Write lyrics". Each runs on the GPU queue; the answer replaces the
//! words, with Undo. Video › Generate and References have "Describe a video", Music › Generate "Describe a song"
//! (docs/prompt-helper.md#describe-a-video). Beside them (docs/prompt-helper.md#your-own-instructions): the wording menu (which instruction Improve wording gives the helper:
//! Automatic, artlab's, or one of the person's own) and Change wording (the words with one change; with the result on screen looked at,
//! what is off in it corrected).

use std::path::PathBuf;

use artlab_core::wording::{Choice, Picked, WordingTask};
use artlab_engines::catalog::{LLAMA_VULKAN, MUSIC_CAPTIONER};
use artlab_pipeline::{Made, MusicBrief, PromptKind, RecordBrief, Whose, Words, WordsJob, WordsTask, words};
use bevy_egui::egui;
use egui::RichText;

use artlab_geo::marks;

use super::generate;
use crate::state::{Helper, HelperFor, Studio, TaskState};
use crate::theme::{self, ACCENT, TEXT3, icon};

/// The words the helper works on, as they are in the form.
fn words(studio: &Studio, target: HelperFor) -> String {
    match target {
        HelperFor::Generate => studio.pics.form.prompt.clone(),
        HelperFor::Edit => studio.pics.edit.sentence.clone(),
        HelperFor::Inpaint => studio.pics.inpaint.sentence.clone(),
        HelperFor::Compose => studio.pics.compose.sentence.clone(),
        HelperFor::MusicWords => studio.music.form.words.clone(),
        HelperFor::Lyrics => studio.music.form.lyrics.clone(),
        HelperFor::VideoWords => studio.video.form.words.clone(),
        HelperFor::VideoNext => studio.video.form.next.clone(),
        HelperFor::VideoEdit => studio.video.edit.words.clone(),
        HelperFor::ArtistStyle => studio.music.records.form.style.clone(),
        HelperFor::Cover => studio.music.records.cover.shows.clone(),
        HelperFor::Blend => studio.music.form.blend.clone(),
        HelperFor::TrackList => String::new(),
        HelperFor::StyleCreateDesc => studio.pics.style_form.description.clone(),
        HelperFor::StyleImportDesc => studio.pics.style_form.import_description.clone(),
    }
}

fn set_words(studio: &mut Studio, target: HelperFor, text: String) {
    match target {
        HelperFor::Generate => studio.pics.form.prompt = text,
        HelperFor::Edit => studio.pics.edit.sentence = text,
        HelperFor::Inpaint => studio.pics.inpaint.sentence = text,
        HelperFor::Compose => studio.pics.compose.sentence = text,
        HelperFor::MusicWords => studio.music.form.words = text,
        HelperFor::Lyrics => studio.music.form.lyrics = text,
        HelperFor::VideoWords => studio.video.form.words = text,
        HelperFor::VideoNext => studio.video.form.next = text,
        HelperFor::VideoEdit => studio.video.edit.words = text,
        HelperFor::ArtistStyle => studio.music.records.form.style = text,
        HelperFor::Cover => studio.music.records.cover.shows = text,
        HelperFor::Blend => studio.music.form.blend = text,
        HelperFor::TrackList => {}
        HelperFor::StyleCreateDesc => studio.pics.style_form.description = text,
        HelperFor::StyleImportDesc => studio.pics.style_form.import_description = text,
    }
}

/// Whether the helper can run.
pub(crate) fn helper_ready(studio: &Studio) -> bool {
    studio.set_ready(artlab_core::settings::SetModel::Helper) && studio.ready(LLAMA_VULKAN.id)
}

/// Whether picture/style description can run (Gemma helper or Qwen3-VL vision encoder + llama-server).
pub(crate) fn describer_ready(studio: &Studio) -> bool {
    (studio.set_ready(artlab_core::settings::SetModel::Helper) || crate::ui::qwen_ready(studio)) && studio.ready(LLAMA_VULKAN.id)
}

/// The instruction Improve wording (Write lyrics) uses for `target`.
fn wording_task(target: HelperFor) -> WordingTask {
    match target {
        HelperFor::Generate | HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => WordingTask::Image,
        HelperFor::Edit | HelperFor::Inpaint | HelperFor::Compose => WordingTask::ImageEdit,
        HelperFor::MusicWords | HelperFor::ArtistStyle => WordingTask::Music,
        HelperFor::Cover => WordingTask::Cover,
        HelperFor::Blend => WordingTask::Blend,
        HelperFor::TrackList => WordingTask::TrackList,
        HelperFor::Lyrics => WordingTask::Lyrics,
        HelperFor::VideoWords | HelperFor::VideoNext => WordingTask::Video,
        HelperFor::VideoEdit => WordingTask::VideoEdit,
    }
}

/// What kind of prompt the box for `target` holds, for Change wording.
fn prompt_kind(target: HelperFor) -> PromptKind {
    match target {
        HelperFor::Generate | HelperFor::Cover | HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => PromptKind::Picture,
        HelperFor::Edit | HelperFor::Inpaint | HelperFor::Compose => PromptKind::PictureEdit,
        HelperFor::MusicWords | HelperFor::ArtistStyle | HelperFor::Blend | HelperFor::TrackList => PromptKind::MusicDescription,
        HelperFor::Lyrics => PromptKind::Lyrics,
        HelperFor::VideoWords | HelperFor::VideoNext => PromptKind::Video,
        HelperFor::VideoEdit => PromptKind::VideoEdit,
    }
}

/// The LoRA files switched on in the form `target` belongs to (an instruction may be linked to one,
/// docs/prompt-helper.md#your-own-instructions).
fn loras_on(studio: &Studio, target: HelperFor) -> Vec<String> {
    match target {
        HelperFor::Generate => studio.pics.form.loras.iter().map(|(n, _)| n.clone()).collect(),
        HelperFor::Edit => studio.pics.edit.loras.iter().map(|(n, _)| n.clone()).collect(),
        HelperFor::Inpaint => studio.pics.inpaint.loras.iter().map(|(n, _)| n.clone()).collect(),
        HelperFor::Compose => studio.pics.compose.loras.iter().map(|(n, _)| n.clone()).collect(),
        HelperFor::VideoWords | HelperFor::VideoNext | HelperFor::VideoEdit => {
            studio.video.form.loras.iter().map(|(p, _)| p.display().to_string()).collect()
        }
        _ => Vec::new(),
    }
}

/// The helper's answer arrived: it replaces the words (the shape follows Generate's suggestion).
pub(crate) fn answer(studio: &mut Studio, h: &Helper, w: Words) {
    let target = h.target;
    if target == HelperFor::TrackList {
        return studio.music.records.list.answer(w.songs);
    }
    set_words(studio, target, w.text.clone());
    if h.lyrics_write {
        studio.music.form.record_generated_lyrics(&h.before, &w.text);
    }
    if h.change {
        return;
    }
    if target == HelperFor::VideoWords {
        // The spoken lines, the sound and the music are in H3's form now.
        let f = &mut studio.video.form;
        // A described clip's times count its own seconds.
        if let Some(s) = w.length {
            f.seconds = s.round().clamp(artlab_engines::video::MIN_SECONDS, artlab_engines::video::MAX_SECONDS);
        }
        f.lines.clear();
        f.sound.clear();
        f.music.clear();
    }
    if target == HelperFor::VideoEdit {
        studio.video.edit.sound.clear();
        studio.video.edit.music.clear();
    }
    if target == HelperFor::Generate
        && !studio.pics.form.sketch.active()
        && let Some(r) = &w.ratio
    {
        if let Some(i) = generate::SHAPES.iter().position(|(l, _, _)| l == r) {
            studio.pics.form.shape = i;
        } else if let Some((a, b)) =
            r.split_once(':').and_then(|(a, b)| Some((a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?)))
        {
            // The nearest of Qwen's own shapes.
            let want = a / b;
            studio.pics.form.shape = (0..generate::SHAPES.len())
                .min_by_key(|&i| {
                    let (_, w, h) = generate::SHAPES[i];
                    ((w as f64 / h as f64 - want).abs() * 1000.0) as i64
                })
                .unwrap_or(0);
        }
    }
}

pub(crate) fn start(studio: &mut Studio, target: HelperFor, mut job: WordsJob) {
    let before = words(studio, target);
    if job.instruction.is_none() {
        job.instruction = job.task.wording().and_then(|t| studio.instructions.pick(t, &loras_on(studio, target)).text());
    }
    let change = matches!(job.task, WordsTask::Change(_) | WordsTask::ChangeSeen(_));
    let lyrics_write = job.task == WordsTask::Lyrics;
    let id = studio.runner.words(job);
    let f = &studio.video.form;
    let video = (target == HelperFor::VideoWords).then(|| (f.lines.clone(), f.sound.clone(), f.music.clone(), f.seconds));
    studio.helper = Some(Helper { task: id, target, before, done: false, change, lyrics_write, note: None, video });
}

fn job(task: WordsTask, text: String, pictures: Vec<PathBuf>) -> WordsJob {
    WordsJob { task, text, pictures, ..Default::default() }
}

/// Whether an art style is currently selected in `target`'s form (meaning Improve / Change wording should
/// keep the prompt medium-neutral so the user can swap art styles freely without re-running the helper).
fn has_active_style(studio: &Studio, target: HelperFor) -> bool {
    match target {
        HelperFor::Generate => studio.pics.form.style_id.is_some(),
        HelperFor::Edit => studio.pics.edit.style_id.is_some(),
        HelperFor::Compose => studio.pics.compose.style_id.is_some(),
        _ => false,
    }
}

/// Start Improve wording for `target` (used by both the helper row and the style picker's "Make wording style-neutral" link).
pub(crate) fn run_improve(studio: &mut Studio, target: HelperFor) {
    if studio.helper.as_ref().is_some_and(|h| !h.done) {
        return studio.toast("The helper is still busy with the last one.", true);
    }
    if let Some(job) = improve_inputs(studio, target) {
        start(studio, target, job);
    }
}

/// What the helper's main link sends for `target`: the words, and the pictures or the song they are about.
fn improve_inputs(studio: &mut Studio, target: HelperFor) -> Option<WordsJob> {
    let style_neutral = has_active_style(studio, target);
    match target {
        HelperFor::Generate => {
            let f = &studio.pics.form;
            let pictures = if f.sketch.active() {
                let (w, h) = f.size();
                let work = studio.runner.library().words_work();
                f.sketch.export(&work, w, h).ok().into_iter().collect()
            } else {
                vec![]
            };
            Some(WordsJob { style_neutral, ..job(WordsTask::Improve, f.prompt.trim().to_string(), pictures) })
        }
        HelperFor::Edit => {
            let e = &studio.pics.edit;
            let src = e.source.clone()?;
            // The marks drawn in, so "the red circle" means something to the rewriter.
            let mut first = src.file.clone();
            if !e.marks.is_empty() {
                let work = studio.runner.library().words_work();
                let out = work.join("edit-marked.png");
                let drawn = (|| -> anyhow::Result<()> {
                    std::fs::create_dir_all(&work)?;
                    let img = artlab_geo::picture::open(&src.file)?.to_rgba8();
                    let m = marks::draw(img.width(), img.height(), &e.marks, theme::FIRA_MEDIUM);
                    artlab_geo::studio::with_marks(&img, &m).save(&out)?;
                    Ok(())
                })();
                if drawn.is_ok() {
                    first = out;
                }
            }
            let pictures = std::iter::once(first).chain(e.borrow.iter().cloned()).collect();
            Some(WordsJob { style_neutral, ..job(WordsTask::ImproveEdit, e.sentence.trim().to_string(), pictures) })
        }
        HelperFor::Inpaint => {
            let f = &studio.pics.inpaint;
            let src = f.source.clone()?;
            // The picture with the painted area greyed out, as Qwen-Image sees it, so the helper knows where the new thing goes.
            let mut pic = src.file.clone();
            if let Some(m) = f.masks.get(f.active).filter(|m| m.painted) {
                let work = studio.runner.library().words_work();
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
                let out = work.join(format!("inpaint-guide-{stamp}.png"));
                let drawn = (|| -> anyhow::Result<()> {
                    std::fs::create_dir_all(&work)?;
                    let img = artlab_geo::picture::open(&src.file)?;
                    let flat = artlab_geo::brush::opaque(&img);
                    let mask = if m.mask.dimensions() == flat.dimensions() {
                        m.mask.clone()
                    } else {
                        image::imageops::resize(&m.mask, flat.width(), flat.height(), image::imageops::FilterType::Triangle)
                    };
                    artlab_geo::brush::guide(&flat, &mask).save(&out)?;
                    Ok(())
                })();
                if drawn.is_ok() {
                    pic = out;
                }
            }
            Some(job(WordsTask::ImproveEdit, f.sentence.trim().to_string(), vec![pic]))
        }
        HelperFor::Compose => {
            let f = &studio.pics.compose;
            if f.pictures.is_empty() {
                return None;
            }
            let text = f.sent().replace(super::compose::KEEP_FACES, "").trim().to_string();
            Some(WordsJob { style_neutral, ..job(WordsTask::ImproveEdit, text, f.pictures.iter().map(|(p, _)| p.clone()).collect()) })
        }
        HelperFor::MusicWords | HelperFor::Lyrics => {
            // On a record, the lyrics are for the song with its artist style, and the words only for what is its own.
            let whose = crate::music_studio::song_style(studio).map_or(Whose::Song, Whose::OnRecord);
            let sung = crate::music_studio::read_by_model(studio, true);
            let f = &studio.music.form;
            let (lyrics, avoid_lyrics) = if target == HelperFor::Lyrics { f.lyrics_request() } else { (f.lyrics.clone(), Vec::new()) };
            let music = MusicBrief { whose, vocals: f.vocals, seconds: f.seconds, language: f.language.clone(), lyrics, avoid_lyrics };
            let (task, text) =
                if target == HelperFor::Lyrics { (WordsTask::Lyrics, sung) } else { (WordsTask::MusicWords, f.words.trim().to_string()) };
            Some(WordsJob { task, text, music: Some(music), ..Default::default() })
        }
        HelperFor::ArtistStyle => {
            let music = Some(MusicBrief { whose: Whose::Artist, ..Default::default() });
            let text = studio.music.records.form.style.trim().to_string();
            Some(WordsJob { task: WordsTask::MusicWords, text, music, ..Default::default() })
        }
        HelperFor::Cover => {
            crate::music_studio::keep_record(studio);
            let id = studio.music.records.open.clone()?;
            let a = studio.assets.iter().find(|a| a.id == id)?;
            let record = Some(RecordBrief::of(&studio.runner.library(), a));
            let text = studio.music.records.cover.shows.trim().to_string();
            Some(WordsJob { task: WordsTask::Cover, text, record, ..Default::default() })
        }
        // They ask in their own way (Generate's blend, Records' track list).
        HelperFor::Blend | HelperFor::TrackList => None,
        HelperFor::VideoNext => next_inputs(studio),
        HelperFor::VideoEdit => {
            let e = &studio.video.edit;
            let (_, clip) = e.source.clone()?;
            let lib = studio.runner.library();
            match artlab_pipeline::video_edit::edit_words(&lib, &clip, &e.words, &e.pictures, e.new_sound, &e.sound, &e.music) {
                Ok(job) => Some(job),
                Err(e) => {
                    studio.toast(format!("{e:#}"), true);
                    None
                }
            }
        }
        HelperFor::VideoWords => {
            use artlab_pipeline::RefKind;
            let f = &studio.video.form;
            let refs_on = studio.video.tool == crate::video_studio::VideoPanel::References;
            let lines: Vec<(String, String, String)> =
                f.lines.iter().map(|l| (l.who.clone(), l.language.clone(), l.words.clone())).collect();
            let refs: Vec<(String, &str)> = if refs_on {
                f.refs
                    .iter()
                    .map(|(p, n)| {
                        let what = match RefKind::of(p) {
                            Some(RefKind::Picture) => "picture",
                            Some(RefKind::Video) => "clip",
                            _ => "sound",
                        };
                        (n.clone(), what)
                    })
                    .collect()
            } else {
                vec![]
            };
            let (frames, pictures) = if refs_on {
                let pics =
                    f.refs.iter().filter(|(p, _)| RefKind::of(p) == Some(RefKind::Picture)).map(|(p, _)| p.clone()).take(4).collect();
                (words::VideoFrames::None, pics)
            } else {
                words::video_keyframe_pictures(f.start.as_deref(), f.end.as_deref(), f.looped)
            };
            let secs = artlab_engines::video::seconds_of(artlab_engines::video::frames_for(f.seconds));
            let text = words::video_words_ask(&f.words, secs, f.silent, &lines, &f.sound, &f.music, &refs, frames);
            Some(WordsJob { task: WordsTask::VideoWords, text, pictures, ..Default::default() })
        }
        HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => None,
    }
}

/// Extend's words: the idea, what the open clip was made from and its last frame.
fn next_inputs(studio: &mut Studio) -> Option<WordsJob> {
    let (_, clip) = crate::video_studio::shown(studio)?.1?;
    let f = &studio.video.form;
    match artlab_pipeline::video::next_words(&studio.runner.library(), &clip, &f.next, f.seconds) {
        Ok(job) => Some(job),
        Err(e) => {
            studio.toast(format!("{e:#}"), true);
            None
        }
    }
}

/// Describe a picture: its description becomes Generate's.
pub(crate) fn describe(studio: &mut Studio, file: PathBuf) {
    if studio.helper.as_ref().is_some_and(|h| !h.done) {
        return studio.toast("The helper is still busy with the last one.", true);
    }
    start(studio, HelperFor::Generate, job(WordsTask::Describe, String::new(), vec![file]));
}

/// Describe a video: H3's form for a clip like it becomes Generate's (or References') words.
pub(crate) fn describe_video(studio: &mut Studio, file: PathBuf) {
    if studio.helper.as_ref().is_some_and(|h| !h.done) {
        return studio.toast("The helper is still busy with the last one.", true);
    }
    let silent = studio.video.form.silent;
    start(studio, HelperFor::VideoWords, WordsJob { task: WordsTask::DescribeVideo, clip: Some(file), silent, ..Default::default() });
}

/// Describe a song: its description becomes Music › Generate's words (docs/prompt-helper.md#describe-a-song), or a record's artist style.
pub(crate) fn describe_song(studio: &mut Studio, file: PathBuf, target: HelperFor) {
    if studio.helper.as_ref().is_some_and(|h| !h.done) {
        return studio.toast("The helper is still busy with the last one.", true);
    }
    start(studio, target, WordsJob { task: WordsTask::DescribeSong, clip: Some(file), ..Default::default() });
}

const NOT_READY: &str = "Needs the prompt helper (Gemma 4 12B Heretic) and llama.cpp: install them in Setup";

/// The helper's row under a text box: Improve wording (in Image › Generate also Describe a picture; under the
/// lyrics Write lyrics), its progress while it runs, Undo after.
pub(crate) fn row(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, target: HelperFor) {
    let mine = studio.helper.clone().filter(|h| h.target == target);
    let running = mine.as_ref().filter(|h| !h.done).map(|h| h.task);
    let busy_elsewhere = studio.helper.as_ref().is_some_and(|h| !h.done && h.target != target);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if let Some(task) = running {
            let t = studio.tasks.get(&task).cloned();
            let text = match t.as_ref().map(|t| (&t.state, t.progress.as_ref())) {
                Some((TaskState::Queued, _)) | None => "Waiting for the GPU …".to_string(),
                Some((_, Some(p))) => p.phase.clone(),
                Some(_) => "Starting …".to_string(),
            };
            ui.add(egui::Spinner::new().size(12.0).color(*ACCENT));
            ui.label(RichText::new(text).size(12.5).color(*ACCENT));
            if theme::link(ui, icon::X, "Stop", true).clicked() {
                studio.runner.cancel(task);
            }
            return;
        }
        let ready = helper_ready(studio);
        let has_words = match target {
            // Lyrics start from the description, or from a theme in the lyrics box.
            HelperFor::Lyrics => !studio.music.form.words.trim().is_empty() || !studio.music.form.lyrics.trim().is_empty(),
            // Written from the record.
            HelperFor::Cover => true,
            // Start/end frames give the helper enough to write a prompt from even before typing an idea.
            HelperFor::VideoWords
                if studio.video.tool == crate::video_studio::VideoPanel::Generate
                    && (studio.video.form.start.is_some() || studio.video.form.end.is_some()) =>
            {
                true
            }
            _ => !words(studio, target).trim().is_empty(),
        };
        let has_pictures = match target {
            HelperFor::Edit => studio.pics.edit.source.is_some(),
            HelperFor::Inpaint => studio.pics.inpaint.source.is_some(),
            HelperFor::Compose => !studio.pics.compose.pictures.is_empty(),
            HelperFor::VideoNext => crate::video_studio::shown(studio).is_some_and(|(_, f)| f.is_some()),
            HelperFor::VideoEdit => studio.video.edit.source.is_some(),
            _ => true,
        };
        let ok = ready && has_words && has_pictures && !busy_elsewhere;
        let what;
        let hint = if !ready {
            NOT_READY
        } else if !has_pictures {
            if matches!(target, HelperFor::VideoNext | HelperFor::VideoEdit) { "Open a video first" } else { "Pick the pictures first" }
        } else if !has_words {
            match target {
                HelperFor::Lyrics => "Describe the song above, or write a theme or a few lines here first",
                HelperFor::MusicWords => "Write a few words first: the helper turns them into a full description",
                HelperFor::ArtistStyle => "Write a few words first: the helper turns them into the sound all songs share",
                HelperFor::VideoWords => "Write a few words first: the helper writes them out shot by shot, with the sound",
                HelperFor::VideoNext => "Write a few words first: the helper writes out what happens next",
                HelperFor::VideoEdit => "Say what should change first: the helper spells it out",
                _ => "Write a few words first: the helper turns them into the long description Qwen-Image 2.1 likes",
            }
        } else {
            let neutral = has_active_style(studio, target);
            let text = match target {
                HelperFor::Generate if neutral => {
                    "Writes your words out as a style-neutral scene description (no camera or medium words, so you can swap art styles freely) and picks a shape"
                }
                HelperFor::Generate => "Writes your words out as a full description and picks a shape",
                HelperFor::Edit | HelperFor::Compose if neutral => {
                    "Reads the pictures and spells the change out without locking in a conflicting medium"
                }
                HelperFor::Edit | HelperFor::Compose => "Reads the pictures and spells the change out",
                HelperFor::Inpaint => "Reads the picture (with the painted area greyed out) and spells out what goes there",
                HelperFor::MusicWords if crate::music_studio::song_style(studio).is_some() => {
                    "Writes out what is this song's own beside the artist style: tempo or feel, lead instruments, how it unfolds"
                }
                HelperFor::MusicWords => "Writes a full description: genre, instruments, groove, tempo, mood, voice",
                HelperFor::ArtistStyle => {
                    "Writes out what all songs of the record share: genre, instruments, drums, production, voice, a range of tempos"
                }
                HelperFor::Cover => {
                    "Reads the title, the artist style and the songs, and writes one strong picture for the cover. Words you wrote here are kept as your wish"
                }
                HelperFor::Blend | HelperFor::TrackList | HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => "",
                HelperFor::VideoWords => {
                    "Writes MiniMax H3's own form: shot by shot with times, camera and light, the spoken lines in place, the sounds and the music; it looks at the start/end or reference pictures picked"
                }
                HelperFor::VideoEdit => {
                    "Looks at the clip's first, middle and last frame and the pictures, and spells the edit out: what changes, how it looks, what stays"
                }
                HelperFor::VideoNext => {
                    "Writes what happens next in MiniMax H3's own form, moment by moment, in the same shot; it looks at the clip's last frame and knows what the clip was made from"
                }
                HelperFor::Lyrics if studio.music.form.lyrics_is_draft() => {
                    "Writes a fresh set of lyrics instead of the current draft, keeping your original theme"
                }
                HelperFor::Lyrics => {
                    "Writes lyrics with sections, sized to the length and in the language picked; anything here is kept as the theme or as your own lines"
                }
            };
            what = with_time(studio, text, task_of(target));
            &what
        };
        let (glyph, label) = if target == HelperFor::Lyrics { (icon::PEN_NIB, "Write lyrics") } else if target == HelperFor::Cover { (icon::SPARKLE, "Write it from the record") } else { (icon::MAGIC_WAND, "Improve wording") };
        if theme::link(ui, glyph, label, ok).on_hover_text(hint).on_disabled_hover_text(hint).clicked()
            && let Some(job) = improve_inputs(studio, target)
        {
            start(studio, target, job);
        }
        if target == HelperFor::Lyrics {
            // The lyrics in the box made to fit: shorter when the song ended first, longer when it ran on.
            let has = words::count_sung(&studio.music.form.lyrics) > 0;
            let can = ready && has && !busy_elsewhere;
            for (shorter, glyph, label, what) in [
                (true, icon::ARROWS_IN_LINE_VERTICAL, "Shorten", "Fewer lines, the chorus kept: for when the song ends before the lyrics do"),
                (false, icon::ARROWS_OUT_LINE_VERTICAL, "Extend", "More lines, yours kept word for word: for when the song runs on after them"),
            ] {
                let task = if shorter { WordsTask::ShortenLyrics } else { WordsTask::ExtendLyrics };
                let what = with_time(studio, what, task);
                let hint = if !ready {
                    NOT_READY
                } else if !has {
                    "Write or make the lyrics first"
                } else {
                    &what
                };
                if theme::link(ui, glyph, label, can).on_hover_text(hint).on_disabled_hover_text(hint).clicked() {
                    let text = crate::music_studio::read_by_model(studio, true);
                    let f = &studio.music.form;
                    let music = Some(MusicBrief { vocals: true, seconds: f.seconds, language: f.language.clone(), lyrics: f.lyrics.clone(), ..Default::default() });
                    start(studio, target, WordsJob { task, text, music, ..Default::default() });
                }
            }
        }
        wording_menu(ui, studio, target);
        change_link(ui, studio, ctx, target, ready && !busy_elsewhere);
        if target == HelperFor::Generate {
            let gemma = helper_ready(studio);
            let can = studio.ready(LLAMA_VULKAN.id) && (gemma || crate::ui::qwen_ready(studio)) && !busy_elsewhere;
            let what = if gemma {
                "The helper looks at a picture and writes a description to draw from"
            } else {
                "Qwen3-VL (Qwen-Image's own text encoder) writes a description of a picture to draw from"
            };
            let r = theme::link(ui, icon::EYE, "Describe a picture…", can)
                .on_hover_text(what)
                .on_disabled_hover_text("Needs llama.cpp and the prompt helper (Setup)");
            describe_menu(studio, ctx, &r, target);
        }
        if target == HelperFor::VideoWords {
            let can = ready && !busy_elsewhere;
            let what = with_time(
                studio,
                "The helper looks at a clip, listens for speech, and writes the prompt for one like it: shot by shot, camera, light, spoken lines, sounds. \
                 It hears speech but not music, so check the music line. Of a longer clip it takes the first 15 s",
                WordsTask::DescribeVideo,
            );
            let r = theme::link(ui, icon::EYE, "Describe a video…", can)
                .on_hover_text(what)
                .on_disabled_hover_text(if ready { "The helper is busy" } else { NOT_READY });
            demo_open(ui, &r, "describe");
            describe_menu(studio, ctx, &r, target);
        }
        if matches!(target, HelperFor::MusicWords | HelperFor::ArtistStyle) {
            let ready = studio.ready(MUSIC_CAPTIONER.id) && studio.ready(LLAMA_VULKAN.id);
            let what = with_time(
                studio,
                "The ACE-Step Captioner listens to a song and writes the description for one like it: genre, instruments, mood, voice, how it unfolds. \
                 It leaves out the tempo and the key, and of the singing it tells the voice, not the words",
                WordsTask::DescribeSong,
            );
            let r = theme::link(ui, icon::EAR, "Describe a song…", ready && !busy_elsewhere).on_hover_text(what).on_disabled_hover_text(
                if ready {
                    "The helper is busy"
                } else {
                    "Needs the ACE-Step Captioner (Setup › Music) and llama.cpp with the sound encoder fixed (Setup › Engines)"
                },
            );
            demo_open(ui, &r, "describe");
            describe_menu(studio, ctx, &r, target);
        }
        if let Some(h) = mine.clone().filter(|h| h.done) {
            let now = words(studio, target);
            if now != h.before
                && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "Undo", true).on_hover_text("Back to your own words").clicked()
            {
                undo(studio, h);
            }
        }
    });
    // What the helper saw in the result, so a wrong guess shows.
    if let Some(note) = mine.filter(|h| h.done).and_then(|h| h.note) {
        ui.add(egui::Label::new(theme::weak(note)).wrap());
    }
}

/// The words before the helper's answer, and in Video what the answer took over: lines, sound, music, length.
fn undo(studio: &mut Studio, h: Helper) {
    if h.lyrics_write {
        studio.music.form.undo_lyrics_draft(&h.before);
    }
    set_words(studio, h.target, h.before);
    if let Some(v) = h.video {
        let f = &mut studio.video.form;
        (f.lines, f.sound, f.music, f.seconds) = v;
    }
    studio.helper = None;
}

/// Which instruction Improve wording (Write lyrics) gives the helper: a small menu beside it (docs/prompt-helper.md#your-own-instructions).
pub(crate) fn wording_menu(ui: &mut egui::Ui, studio: &mut Studio, target: HelperFor) {
    let task = wording_task(target);
    let ins = studio.instructions.clone();
    let loras = loras_on(studio, target);
    let picked = ins.pick(task, &loras);
    let choice = ins.choice(task);
    let mine: Vec<_> = ins.of(task).cloned().collect();
    let (text, colour) = match &picked {
        Picked::Artlab => ("artlab's wording".to_string(), *TEXT3),
        Picked::Mine(i, _) => (format!("{} wording", i.name), *ACCENT),
    };
    let r = ui
        .add(egui::Button::new(RichText::new(format!("{text} {}", icon::CARET_DOWN)).size(12.0).color(colour)).frame(false))
        .on_hover_text(match (&choice, &picked) {
            (Choice::Auto, Picked::Mine(_, Some(l))) => format!("The instruction the helper gets: {}, linked to {l}, which is on. Click to pick another.", picked.name()),
            (Choice::Auto, _) => "The instruction the helper gets: Automatic, so artlab's (no LoRA that is on has one of your own). Click to pick another, or write your own in Setup.".to_string(),
            _ => format!("The instruction the helper gets: {}, picked by hand. Click to pick another.", picked.name()),
        });
    demo_open(ui, &r, "wording");
    let mut chosen = None;
    let mut setup = false;
    egui::Popup::menu(&r).width(300.0).show(|ui| {
        ui.label(RichText::new(format!("INSTRUCTIONS · {}", task.label().to_uppercase())).font(theme::medium(10.5)).color(*TEXT3));
        ui.add_space(2.0);
        let auto_line = match ins.linked(task, &loras) {
            Some((i, l)) => format!("now {}: {l} is on", i.name),
            None if task.has_loras() => "a LoRA's own when one is on, else artlab's".to_string(),
            None => "artlab's".to_string(),
        };
        let mut entry = |ui: &mut egui::Ui, c: Choice, name: &str, line: String| {
            let on = c == choice;
            let resp = ui.add(
                egui::Button::selectable(
                    on,
                    egui::text::LayoutJob::simple_singleline(String::new(), egui::FontId::default(), *theme::TEXT),
                )
                .min_size(egui::vec2(ui.available_width(), 38.0)),
            );
            let p = ui.painter();
            let x = resp.rect.left() + 10.0;
            p.text(
                egui::pos2(x, resp.rect.top() + 12.0),
                egui::Align2::LEFT_CENTER,
                name,
                theme::medium(13.0),
                if on { *ACCENT } else { *theme::TEXT },
            );
            p.text(egui::pos2(x, resp.rect.top() + 27.0), egui::Align2::LEFT_CENTER, line, egui::FontId::proportional(11.5), *TEXT3);
            if on {
                p.text(
                    resp.rect.right_center() - egui::vec2(10.0, 0.0),
                    egui::Align2::RIGHT_CENTER,
                    icon::CHECK,
                    egui::FontId::proportional(14.0),
                    *ACCENT,
                );
            }
            if resp.clicked() && !on {
                chosen = Some(c);
            }
        };
        entry(ui, Choice::Auto, "Automatic", auto_line);
        entry(ui, Choice::Artlab, "artlab's", "the built-in instruction".into());
        for i in &mine {
            let line = if i.loras.is_empty() { "yours".to_string() } else { format!("yours · for {}", i.loras.join(", ")) };
            entry(ui, Choice::Mine(i.name.clone()), &i.name, line);
        }
        ui.separator();
        if ui.button(format!("{}  Write your own in Setup…", icon::NOTE_PENCIL)).clicked() {
            setup = true;
        }
    });
    if let Some(c) = chosen {
        save_choice(studio, task, c);
    }
    if setup {
        crate::setup::open_instructions(studio, task);
    }
}

/// `ARTLAB_HELPER_POPUP=wording|change|describe` opens that menu once, on the first helper row drawn (screenshots).
fn demo_open(ui: &egui::Ui, r: &egui::Response, what: &str) {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if std::env::var("ARTLAB_HELPER_POPUP").as_deref() == Ok(what) && !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        egui::Popup::open_id(ui.ctx(), egui::Popup::default_response_id(r));
    }
}

/// Remember which instruction runs for `task`.
fn save_choice(studio: &mut Studio, task: WordingTask, c: Choice) {
    let mut s = studio.runner.settings();
    s.helper_instructions.set_choice(task, c);
    match studio.runner.save_settings(s.clone()) {
        Ok(()) => {
            studio.instructions = s.helper_instructions.clone();
            studio.settings_edit = s;
        }
        Err(e) => studio.toast(format!("Couldn't save the choice: {e:#}"), true),
    }
}

/// What Improve wording (or Write lyrics) asks the helper for.
fn task_of(target: HelperFor) -> WordsTask {
    match target {
        HelperFor::Generate => WordsTask::Improve,
        HelperFor::Edit | HelperFor::Inpaint | HelperFor::Compose => WordsTask::ImproveEdit,
        HelperFor::MusicWords | HelperFor::ArtistStyle => WordsTask::MusicWords,
        HelperFor::Cover => WordsTask::Cover,
        HelperFor::Blend => WordsTask::Blend,
        HelperFor::TrackList => WordsTask::TrackList,
        HelperFor::Lyrics => WordsTask::Lyrics,
        HelperFor::VideoWords | HelperFor::VideoNext => WordsTask::VideoWords,
        HelperFor::VideoEdit => WordsTask::VideoEditWords,
        HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => WordsTask::DescribeStyle,
    }
}

/// A hint with how long the helper should take (docs/studio-ui.md#run-times).
fn with_time(studio: &Studio, text: &str, task: WordsTask) -> String {
    format!("{text} ({})", crate::ui::about(studio.runner.estimate_words(task).seconds))
}

/// The result on screen that was made in `target`'s tool, with a name for it ("Knight v3"): what Change wording can look at.
fn result(studio: &Studio, target: HelperFor) -> Option<(String, Made)> {
    use artlab_core::plan::Step;
    let (step, (a, file)) = match target {
        HelperFor::Cover => (Step::Picture, crate::music_studio::cover_shown(studio).map(|(a, i, f)| (a, Some((i, f))))?),
        // No one song is the artist's.
        HelperFor::ArtistStyle | HelperFor::Blend | HelperFor::TrackList | HelperFor::StyleCreateDesc | HelperFor::StyleImportDesc => {
            return None;
        }
        HelperFor::Generate | HelperFor::Edit | HelperFor::Inpaint | HelperFor::Compose => (Step::Picture, super::shown(studio)?),
        HelperFor::MusicWords | HelperFor::Lyrics => (Step::Music, crate::music_studio::shown(studio)?),
        HelperFor::VideoWords | HelperFor::VideoNext | HelperFor::VideoEdit => (Step::Video, crate::video_studio::shown(studio)?),
    };
    let (i, file) = file?;
    let mut made = Made::of(&file, prompt_kind(target)).filter(|m| m.file.is_file())?;
    let tools: &[&str] = match target {
        HelperFor::Generate | HelperFor::MusicWords | HelperFor::Lyrics | HelperFor::Cover => &["generate"],
        HelperFor::Edit | HelperFor::VideoEdit => &["edit"],
        HelperFor::Inpaint => &["inpaint"],
        HelperFor::Compose => &["compose"],
        HelperFor::VideoWords => &["generate", "references"],
        HelperFor::VideoNext => &["extend"],
        _ => &[],
    };
    if !tools.contains(&made.tool.as_str()) {
        return None;
    }
    // The names the words call the pictures by.
    let named: &[(PathBuf, String)] = match target {
        HelperFor::Compose => &studio.pics.compose.pictures,
        HelperFor::VideoWords => &studio.video.form.refs,
        HelperFor::VideoEdit => &studio.video.edit.pictures,
        _ => &[],
    };
    for (file, what) in &mut made.sources {
        if let Some((_, n)) = named.iter().find(|(f, n)| f == file && !n.is_empty()) {
            *what = format!("@{n}, {what}");
        }
    }
    let n = a.step(step).map_or(i + 1, |s| s.number(i));
    Some((format!("{} v{n}", crate::ui::truncate(&a.name, 26)), made))
}

/// Whether Change wording looks at the result: as switched by hand for this one, else when the words are still those it
/// was made from (but for some changes).
fn looks(studio: &Studio, target: HelperFor, made: &Made) -> bool {
    match &studio.change_look {
        Some((file, on)) if *file == made.file => *on,
        _ => made.fits(&words(studio, target)),
    }
}

/// What Change wording needs to look at a result of `target`'s, if it isn't there.
fn cant_look(studio: &Studio, target: HelperFor) -> Option<&'static str> {
    let song = matches!(target, HelperFor::MusicWords | HelperFor::Lyrics);
    (song && !studio.ready(MUSIC_CAPTIONER.id)).then_some("Needs the ACE-Step Captioner, which listens to the song (Setup › Music)")
}

/// "Look at the result": the result on screen with its thumbnail and a switch. Returns the result to look at.
fn look_row(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, target: HelperFor) -> Option<Made> {
    let song = matches!(target, HelperFor::MusicWords | HelperFor::Lyrics);
    let Some((name, made)) = result(studio, target) else {
        if target == HelperFor::ArtistStyle {
            return None;
        }
        let what = match target {
            HelperFor::MusicWords | HelperFor::Lyrics => "a song made here is in the player: the helper has it listened to first",
            HelperFor::VideoWords | HelperFor::VideoNext | HelperFor::VideoEdit => {
                "a video made with this tool is in the player: the helper looks at it first"
            }
            HelperFor::Cover => "a cover is made: the helper looks at it first",
            _ => "a picture made with this tool is on the canvas: the helper looks at it first",
        };
        ui.add(
            egui::Label::new(RichText::new(format!("You can also say what is off in a result, once {what}.")).size(11.5).color(*TEXT3))
                .wrap(),
        );
        return None;
    };
    let missing = cant_look(studio, target);
    let mut on = missing.is_none() && looks(studio, target, &made);
    let was = on;
    ui.horizontal(|ui| {
        let thumb = match target {
            _ if song => None,
            HelperFor::VideoWords | HelperFor::VideoNext | HelperFor::VideoEdit => crate::video_studio::poster(&made.file),
            _ => Some(made.file.clone()),
        };
        let (r, _) = ui.allocate_exact_size(egui::vec2(44.0, 44.0), egui::Sense::hover());
        ui.painter().rect_filled(r, 6, *theme::CARD);
        match thumb.and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, &p, 128)) {
            Some(t) => {
                crate::ui::picture_in(ui, &t, r, false);
            }
            None => {
                let glyph = if song { icon::EAR } else { icon::EYE };
                ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, glyph, egui::FontId::proportional(18.0), *TEXT3);
            }
        }
        ui.vertical(|ui| {
            let sub = match missing {
                Some(m) => m.to_string(),
                None if !made.fits(&words(studio, target)) => format!("{name} · made from other words"),
                None => name,
            };
            theme::toggle_row(ui, &mut on, if song { "Listen to the result" } else { "Look at the result" }, &sub, missing.is_none());
        });
    });
    if on != was {
        studio.change_look = Some((made.file.clone(), on));
    }
    on.then_some(made)
}

/// Change wording: say what should change, and the helper gives the words back with that change
/// (docs/prompt-helper.md#your-own-instructions). With the
/// result looked at (docs/prompt-helper.md#change-wording-from-the-result), say what is off in it, and the helper corrects the words that
/// led there.
fn change_link(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, target: HelperFor, can: bool) {
    let kind = prompt_kind(target);
    let has = !words(studio, target).trim().is_empty();
    let what = with_time(
        studio,
        "Say what should change (\"night instead of day\", \"the chorus about leaving\"), or what is off in the result (\"the art style isn't what I wanted\"): \
         the helper looks at the result, changes just that and keeps the rest word for word",
        WordsTask::ChangeSeen(kind),
    );
    let hint = if !helper_ready(studio) {
        NOT_READY
    } else if !has {
        "Write or make the words first: then say what should change, and the helper changes just that"
    } else {
        &what
    };
    let r = theme::link(ui, icon::PENCIL_LINE, "Change wording…", can && has).on_hover_text(hint).on_disabled_hover_text(hint);
    demo_open(ui, &r, "change");
    let mut go = None;
    egui::Popup::menu(&r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).width(380.0).show(|ui| {
        let made = look_row(ui, studio, ctx, target);
        ui.add_space(4.0);
        let ask = match (&made, target) {
            (None, _) => "What should change?",
            (_, HelperFor::MusicWords | HelperFor::Lyrics) => "What is off in the song, or should be different?",
            _ => "What is off in it, or should be different?",
        };
        ui.label(RichText::new(ask).size(12.5).color(*theme::TEXT2));
        let example = match (&made, target) {
            (None, HelperFor::Lyrics) => "the chorus about leaving · German instead of English",
            (None, HelperFor::MusicWords | HelperFor::ArtistStyle) => "slower, 90 BPM · a female voice · no drums",
            (None, _) => "night instead of day · the fox is white · add rain",
            (_, HelperFor::Lyrics) => "the second verse is too wordy · the chorus should be about the train",
            (_, HelperFor::MusicWords) => "not the genre I wanted · the drums are too loud",
            (_, HelperFor::VideoWords | HelperFor::VideoNext) => "the art style isn't what I wanted · she never sits down",
            (_, HelperFor::Edit | HelperFor::Inpaint | HelperFor::VideoEdit) => "the hat is still there · the face changed too",
            _ => "the art style isn't what I wanted · too dark",
        };
        let te = ui.add(
            egui::TextEdit::singleline(&mut studio.change_ask).id_salt("change-wording").desired_width(f32::INFINITY).hint_text(example),
        );
        // Asked first: taking the focus back would hide that Enter gave it up.
        let enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if !te.has_focus() && ui.memory(|m| m.focused().is_none()) {
            te.request_focus();
        }
        ui.horizontal(|ui| {
            let ok = !studio.change_ask.trim().is_empty();
            let task = if made.is_some() { WordingTask::ChangeSeen } else { WordingTask::Change };
            if theme::accent_button(ui, icon::PENCIL_LINE, "Change", ok).clicked() || (enter && ok) {
                go = Some(made);
                ui.close();
            }
            let name = studio.instructions.pick(task, &[]).name();
            ui.label(RichText::new(format!("Enter to change · {name} instruction")).size(11.0).color(*TEXT3));
        });
    });
    if let Some(made) = go {
        let style_neutral = has_active_style(studio, target);
        let job = WordsJob {
            task: if made.is_some() { WordsTask::ChangeSeen(kind) } else { WordsTask::Change(kind) },
            text: words(studio, target),
            change: studio.change_ask.trim().to_string(),
            made,
            style_neutral,
            ..Default::default()
        };
        start(studio, target, job);
    }
}

/// Describe a picture's menu (Describe a video's): the Library's pictures (videos), or a file.
fn describe_menu(studio: &mut Studio, ctx: &egui::Context, r: &egui::Response, target: HelperFor) {
    use crate::state::FilePurpose;
    use artlab_core::plan::Step;
    type Describe = fn(&mut Studio, PathBuf, HelperFor);
    let (step, ask, go, purpose): (Step, &str, Describe, FilePurpose) = match target {
        HelperFor::VideoWords => (Step::Video, "Describe which video?", |s, f, _| describe_video(s, f), FilePurpose::DescribeVideo),
        HelperFor::MusicWords | HelperFor::ArtistStyle => {
            (Step::Music, "Describe which song?", describe_song, FilePurpose::DescribeSong(target))
        }
        _ => (Step::Picture, "Describe which picture?", |s, f, _| describe(s, f), FilePurpose::DescribePicture),
    };
    let lib = studio.runner.library();
    let all: Vec<(String, PathBuf)> = studio
        .assets
        .iter()
        .filter_map(|a| a.current(step).map(|p| (a.name.clone(), lib.abs(a, p))))
        .filter(|(_, p)| p.is_file())
        .take(40)
        .collect();
    egui::Popup::menu(r).show(|ui| {
        ui.set_min_width(240.0);
        ui.label(theme::weak(ask));
        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
            for (name, p) in &all {
                let shown = match step {
                    Step::Video => crate::video_studio::poster(p),
                    Step::Music => None,
                    _ => Some(p.clone()),
                };
                let r = ui.horizontal(|ui| {
                    if let Some(t) = shown.as_ref().and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, p, 128)) {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(egui::vec2(24.0, 24.0)).corner_radius(4));
                    }
                    ui.selectable_label(false, crate::ui::truncate(name, 30))
                });
                if let Some(p) = &shown {
                    crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                }
                if r.inner.clicked() {
                    go(studio, p.clone(), target);
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui.button(format!("{}  From a file…", icon::UPLOAD_SIMPLE)).clicked() {
            crate::ui::pick_file(studio, purpose);
            ui.close();
        }
    });
    let _ = *TEXT3;
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_pipeline::VideoLine;

    #[test]
    fn undo_gives_back_what_a_described_video_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(dir.path());
        let line = VideoLine { who: "the fox".into(), language: "German".into(), words: "Hallo".into() };
        let f = &mut s.video.form;
        (f.words, f.lines, f.sound, f.music, f.seconds) = ("a fox".into(), vec![line], "wind".into(), "harp".into(), 8.0);
        let video = Some((f.lines.clone(), f.sound.clone(), f.music.clone(), f.seconds));
        let h = Helper {
            task: 9999,
            target: HelperFor::VideoWords,
            before: "a fox".into(),
            done: true,
            change: false,
            lyrics_write: false,
            note: None,
            video,
        };
        answer(&mut s, &h, Words { text: "integrated_multimodal_description: …".into(), length: Some(3.8), ..Default::default() });
        let f = &s.video.form;
        assert!(f.lines.is_empty() && f.sound.is_empty() && f.music.is_empty());
        assert_eq!(f.seconds, 4.0);
        undo(&mut s, h);
        let f = &s.video.form;
        assert_eq!((f.words.as_str(), f.lines.len(), f.sound.as_str(), f.music.as_str(), f.seconds), ("a fox", 1, "wind", "harp", 8.0));
    }

    #[test]
    fn inpaint_uses_edit_wording_loras_and_masked_guide() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(dir.path());
        let src = dir.path().join("pic.png");
        image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 100, 50, 255])).save(&src).unwrap();
        s.pics.inpaint.source = Some(super::super::Source { asset: "a".into(), file: src.clone(), into: None });
        s.pics.inpaint.sentence = "a golden buckle".into();
        s.pics.inpaint.loras = vec![("gold.safetensors".into(), 0.8)];
        let mut mask = image::GrayImage::new(16, 16);
        mask.put_pixel(4, 4, image::Luma([255]));
        s.pics.inpaint.masks = vec![super::super::inpaint::NamedMask::new("Mask 1", mask, "painted")];
        assert_eq!(wording_task(HelperFor::Inpaint), WordingTask::ImageEdit);
        assert_eq!(prompt_kind(HelperFor::Inpaint), PromptKind::PictureEdit);
        assert_eq!(loras_on(&s, HelperFor::Inpaint), vec!["gold.safetensors".to_string()]);
        let job = improve_inputs(&mut s, HelperFor::Inpaint).unwrap();
        assert_eq!((job.task, job.text.as_str(), job.pictures.len()), (WordsTask::ImproveEdit, "a golden buckle", 1));
        assert_ne!(job.pictures[0], src, "painted mask produces a greyed guide picture");
        assert!(job.pictures[0].is_file());
        let h = Helper {
            task: 1,
            target: HelperFor::Inpaint,
            before: "a golden buckle".into(),
            done: true,
            change: false,
            lyrics_write: false,
            note: None,
            video: None,
        };
        answer(&mut s, &h, Words { text: "an ornate golden belt buckle".into(), ..Default::default() });
        assert_eq!(s.pics.inpaint.sentence, "an ornate golden belt buckle");
        undo(&mut s, h);
        assert_eq!(s.pics.inpaint.sentence, "a golden buckle");
    }

    #[test]
    fn writing_lyrics_again_reuses_original_theme_and_avoids_previous_drafts() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(dir.path());
        s.music.form.words = "warm indie rock, 124 BPM".into();
        s.music.form.vocals = true;
        s.music.form.lyrics = "missing the last train".into();

        // First write sends the user's theme and no avoided drafts.
        let first = improve_inputs(&mut s, HelperFor::Lyrics).unwrap();
        let b1 = first.music.unwrap();
        assert_eq!(b1.lyrics, "missing the last train");
        assert!(b1.avoid_lyrics.is_empty());

        let draft1 = "[Verse]\nPlatform lights buzz low\n[Chorus]\nWatch the red tail fade";
        let h1 = Helper {
            task: 1,
            target: HelperFor::Lyrics,
            before: "missing the last train".into(),
            done: true,
            change: false,
            lyrics_write: true,
            note: None,
            video: None,
        };
        answer(&mut s, &h1, Words { text: draft1.into(), ..Default::default() });
        assert_eq!(s.music.form.lyrics, draft1);
        assert!(s.music.form.lyrics_is_draft());

        // Second write keeps the original theme and asks to avoid draft1 instead of echoing draft1 word-for-word.
        let second = improve_inputs(&mut s, HelperFor::Lyrics).unwrap();
        let b2 = second.music.unwrap();
        assert_eq!(b2.lyrics, "missing the last train");
        assert_eq!(b2.avoid_lyrics, vec![draft1.to_string()]);

        let draft2 = "[Verse]\nTicket crumpled in my coat\n[Chorus]\nWalk the whole way back";
        let h2 = Helper {
            task: 2,
            target: HelperFor::Lyrics,
            before: draft1.into(),
            done: true,
            change: false,
            lyrics_write: true,
            note: None,
            video: None,
        };
        answer(&mut s, &h2, Words { text: draft2.into(), ..Default::default() });
        let third = improve_inputs(&mut s, HelperFor::Lyrics).unwrap();
        let b3 = third.music.unwrap();
        assert_eq!(b3.lyrics, "missing the last train");
        assert_eq!(b3.avoid_lyrics, vec![draft1.to_string(), draft2.to_string()]);

        // Undo steps back to draft1 while still recognizing it as a draft.
        undo(&mut s, h2);
        assert_eq!(s.music.form.lyrics, draft1);
        assert!(s.music.form.lyrics_is_draft());

        // Hand-editing the lyrics box treats the edited text as the user's own lines again.
        s.music.form.lyrics = "a brand new theme".into();
        assert!(!s.music.form.lyrics_is_draft());
        let fourth = improve_inputs(&mut s, HelperFor::Lyrics).unwrap();
        let b4 = fourth.music.unwrap();
        assert_eq!(b4.lyrics, "a brand new theme");
        assert!(b4.avoid_lyrics.is_empty());
    }

    #[test]
    fn video_prompt_improvement_passes_start_end_and_loop_frames_explicitly() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(dir.path());
        let start = dir.path().join("start.png");
        let end = dir.path().join("end.png");
        s.video.tool = crate::video_studio::VideoPanel::Generate;
        s.video.form.words = "camera glides forward".into();

        // Start frame only.
        s.video.form.start = Some(start.clone());
        let j = improve_inputs(&mut s, HelperFor::VideoWords).unwrap();
        assert_eq!(j.pictures, vec![start.clone()]);
        assert!(j.text.contains("Picture 1 is the clip's first frame (start frame)"));

        // Start and end frames.
        s.video.form.end = Some(end.clone());
        let j = improve_inputs(&mut s, HelperFor::VideoWords).unwrap();
        assert_eq!(j.pictures, vec![start.clone(), end.clone()]);
        assert!(j.text.contains("Picture 1 is the clip's first frame (start frame)"));
        assert!(j.text.contains("Picture 2 is the clip's last frame (end frame)"));

        // Seamless loop ignores any stale end frame.
        s.video.form.looped = true;
        let j = improve_inputs(&mut s, HelperFor::VideoWords).unwrap();
        assert_eq!(j.pictures, vec![start.clone()]);
        assert!(j.text.contains("seamless loop"));
        assert!(!j.text.contains("Picture 2"));

        // End frame only.
        s.video.form.looped = false;
        s.video.form.start = None;
        let j = improve_inputs(&mut s, HelperFor::VideoWords).unwrap();
        assert_eq!(j.pictures, vec![end.clone()]);
        assert!(j.text.contains("Picture 1 is the clip's last frame (end frame), not the first frame"));
    }
}
