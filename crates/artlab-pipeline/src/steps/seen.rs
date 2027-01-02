//! Change wording from the result (docs/prompt-helper.md#change-wording-from-the-result): the person says what is off in a picture, clip
//! or song, and the prompt helper corrects the prompt it was made from after looking at it. A picture it sees itself; of a clip it sees
//! frames and is told what is said in it; it can't hear music (docs/prompt-helper.md#describe-a-video), so the ACE-Step Captioner listens
//! to a song first and the helper reads what it wrote down.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::Library;
use artlab_core::provenance::Record;
use artlab_core::settings::SetModel;
use artlab_engines::catalog::Resolved;
use artlab_engines::llama::{Ask, Session};
use artlab_engines::video::ffmpeg;
use tokio_util::sync::CancellationToken;

use super::On;
use super::video::{VideoJob, VideoTool};
use super::words::{self, NEEDS_HELPER, PromptKind, TOP_K, Words, WordsJob, WordsTask};

/// What a model made, and from what.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Made {
    /// The picture, clip or song.
    pub file: PathBuf,
    /// The tool that made it, as records name it ("generate", "edit" …); empty: not known.
    pub tool: String,
    /// The words it was made from; empty: not known.
    pub prompt: String,
    /// The pictures and clips it was made from, each with what it was to the model ("the picture before the edit").
    pub sources: Vec<(PathBuf, String)>,
    /// Extend: only this many seconds at the end were made from the words.
    pub part: Option<f32>,
}

/// Tools that carry a result on as it is: larger, cut out, trimmed.
const CARRY: [&str; 5] = ["upscale", "sharpen", "cutout", "finish", "redraw"];

/// The most pictures and clips a result was made from that the helper gets to see.
const SOURCES: usize = 4;

impl Made {
    /// What `file` was made from, by its record: for one that was only upscaled, cut out or finished, what the version
    /// before it was made from. `kind` tells a song's description from its lyrics.
    pub fn of(file: &Path, kind: PromptKind) -> Option<Self> {
        let mut at = file.to_path_buf();
        for _ in 0..8 {
            let rec = Record::read(&at)?;
            let s = &rec.settings;
            let tool = s["tool"].as_str()?.to_string();
            if CARRY.contains(&tool.as_str()) {
                at = rec.inputs.first()?.path.clone();
                continue;
            }
            let mut made = Self { file: file.to_path_buf(), ..Default::default() };
            let text = |k: &str| s[k].as_str().unwrap_or("").trim().to_string();
            match kind {
                PromptKind::Picture | PromptKind::PictureEdit => {
                    made.prompt = Some(text("typed")).filter(|t| !t.is_empty()).unwrap_or_else(|| text("prompt"));
                    for (i, f) in rec.inputs.iter().enumerate() {
                        let what = match (tool.as_str(), i) {
                            ("edit", 0) => "the picture before the edit (picture 1)".to_string(),
                            ("inpaint", 0) => "the picture before the inpaint".to_string(),
                            _ => format!("picture {}, which the prompt could take from", i + 1),
                        };
                        made.sources.push((f.path.clone(), what));
                    }
                }
                // A song on a record: its own words, which is what the box has.
                PromptKind::MusicDescription => {
                    made.prompt = Some(text("song_words")).filter(|t| !t.is_empty()).unwrap_or_else(|| text("words"));
                }
                PromptKind::Lyrics => made.prompt = text("lyrics"),
                PromptKind::Video | PromptKind::VideoEdit => {
                    let job = VideoJob::from_record(s)?;
                    made.prompt = if job.typed.trim().is_empty() { job.words.trim().into() } else { job.typed.trim().into() };
                    let mut add = |p: &Path, what: String| made.sources.push((p.to_path_buf(), what));
                    if job.tool == VideoTool::Edit
                        && let Some(src) = rec.inputs.first()
                    {
                        add(&src.path, "the clip before the edit".into());
                    }
                    if let (Some(start), Some(end)) = (&job.start, &job.end)
                        && start == end
                    {
                        add(start, "the picture the clip had to start and end on (seamless loop)".into());
                    } else {
                        for (p, what) in
                            [(&job.start, "the picture the clip had to start from"), (&job.end, "the picture it had to end on")]
                        {
                            if let Some(p) = p {
                                add(p, what.into());
                            }
                        }
                    }
                    for (i, p) in job.pictures.iter().enumerate() {
                        add(p, format!("reference picture {}", i + 1));
                    }
                    for (i, p) in job.videos.iter().enumerate() {
                        add(p, format!("reference clip {}", i + 1));
                    }
                    if job.tool == VideoTool::Extend {
                        made.part = s["seconds_added"].as_f64().map(|v| v as f32);
                        // The part's length counts in the clip as it was made, not in one trimmed since.
                        made.file = at.clone();
                    }
                }
            }
            made.tool = tool;
            return Some(made);
        }
        None
    }

    /// The kind of prompt a result was made with, by its file and record.
    pub fn kind(file: &Path) -> PromptKind {
        use super::video::RefKind;
        let kind = match RefKind::of(file) {
            Some(RefKind::Sound) => return PromptKind::MusicDescription,
            Some(RefKind::Video) => PromptKind::Video,
            _ => PromptKind::Picture,
        };
        match (kind, Self::of(file, kind).as_ref().map(|m| m.tool.as_str())) {
            (PromptKind::Video, Some("edit")) => PromptKind::VideoEdit,
            (PromptKind::Picture, Some("edit" | "inpaint" | "compose")) => PromptKind::PictureEdit,
            _ => kind,
        }
    }

    /// Whether `prompt` is still about what this was made from: the same words but for some changes.
    pub fn fits(&self, prompt: &str) -> bool {
        likeness(&self.prompt, prompt) >= 0.6
    }
}

/// How much of two texts' words is the same, 0–1. Short words ("the", "in") say nothing and don't count, unless there
/// are no others.
fn likeness(a: &str, b: &str) -> f32 {
    let words = |t: &str, least: usize| -> Vec<String> {
        t.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() > least).map(str::to_lowercase).collect()
    };
    let (mut a_, mut b_) = (words(a, 3), words(b, 3));
    if a_.is_empty() || b_.is_empty() {
        (a_, b_) = (words(a, 0), words(b, 0));
    }
    let total = a_.len() + b_.len();
    if total == 0 {
        return 0.0;
    }
    let mut same = 0;
    for w in &a_ {
        if let Some(i) = b_.iter().position(|x| x == w) {
            b_.swap_remove(i);
            same += 2;
        }
    }
    same as f32 / total as f32
}

/// The instruction (docs/prompt-helper.md#change-wording-from-the-result for how it came to be).
pub const CHANGE_SEEN: &str = "You correct a prompt that someone wrote for a generative model, after seeing what the model made from it. You get \
the result, the prompt, and what the person says about the result: what is wrong with it, or what should be \
different. Work out for yourself where the result differs from what the person wants, and what in the prompt led \
the model there: words that pull towards the wrong look, a wish said too weakly, too late or only once, a detail \
left open, parts that contradict each other. Then rewrite those places, so that the next result comes out as the \
person wants.\n\
Rules:\n\
- The person may name a fault or a wish. When they describe something in the result that goes against the prompt \
(\"she never sits down\", while the prompt has her sit down), it is a fault: the prompt was right, so say that \
part more strongly, earlier and in more detail.\n\
- If the person doesn't say what they wanted, the prompt says it: find it there and say it more strongly.\n\
- Say what should be seen or heard, in concrete terms. Never name the wrong thing and never write \"not\", \"no \
longer\", \"instead of\" or \"rather than\": the model makes whatever is named.\n\
- If they say the style is off, make the wanted style the first sentence of the description and say there what it \
looks or sounds like (for a picture: medium, line, shading, colours, texture; for music: genre, instruments, \
groove, production). Then go through the whole prompt and take out or reword every word that belongs to the wrong \
style, such as camera, lens, photographic light, \"realistic\" and fine-texture words in a prompt for a drawing.\n\
- What they like in the result stays: leave what the prompt says about it word for word.\n\
- Correct only what the person speaks of. Everything else stays word for word, also where you see other faults: \
the people, things, actions, places, style and camera. Don't add other things you see in the result.\n\
- Keep the prompt's form: its labels, sections, line breaks, tags and names starting with @. Keep its language \
unless the person asks for another, and about its length.\n\
- Keep everything the person asked for, nudity, sexuality, violence or gore included, plainly and without \
softening, covering up or moralising; anyone nude or in a sexual situation is an adult.\n\
Answer in this form, without markdown, and nothing after it:\n\
SEEN: what the result is like in every point the person speaks of. One sentence.\n\
CAUSE: the words of the prompt that led the model there, or that would work against the wish, quoted; or \
\"none\". These words go, or are reworded, in the corrected prompt.\n\
WANTED: what the person wants in each of those points, spelled out: how it looks or sounds. If they only say that \
something is off, it is what the prompt asks for and the result doesn't have. One or two sentences.\n\
PROMPT:\n\
the whole corrected prompt, every line and label of it, with WANTED worked in. If the style was off, its \
description opens with the wanted style.";

/// What the helper gets to know of a result besides the pictures it sees.
#[derive(Debug, Clone, PartialEq, Default)]
struct Shown {
    /// Frames of a clip; 0: the result is one picture, or a song.
    frames: usize,
    /// A clip's length (of an extended clip, the new part's).
    seconds: f32,
    /// A clip with sound: the lines said in it.
    said: Option<Vec<String>>,
    /// A song: what the captioner wrote down.
    heard: Option<String>,
    /// What each source shown after the result is, and how many pictures stand for it.
    sources: Vec<(String, usize)>,
}

/// What the helper is told: the kind of prompt, what it sees, what the person says and the prompt.
fn ask(kind: PromptKind, says: &str, prompt: &str, made: &Made, shown: &Shown) -> String {
    let mut s = format!("The prompt is {}.\n", kind.what());
    if let Some(heard) = &shown.heard {
        s.push_str(&format!(
            "The result is a piece of music. You can't hear it; a listener wrote down what came out (without the tempo and the key; they \
             may be wrong in details). It is what the model made, not what the person wants:\n{}\n",
            heard.trim()
        ));
        if kind == PromptKind::Lyrics {
            s.push_str(
                "The prompt holds only the words that are sung and their section labels; how the music sounds is set elsewhere. So \
                 answer a wish about the sound with the words alone (their images, tone and line lengths), and add no notes on style, \
                 tempo or instruments.\n",
            );
        }
    } else if shown.frames == 0 {
        s.push_str("The first picture is the result.\n");
    } else {
        let part = if made.part.is_some() { "the part of the clip that was made from the prompt" } else { "the result, a clip" };
        s.push_str(&format!(
            "The first {} pictures are frames of {part}, {:.1} seconds long, in order at even steps from its first to its last.",
            shown.frames, shown.seconds
        ));
        match shown.said.as_deref() {
            None => s.push_str(" It has no sound.\n"),
            Some([]) => s.push_str(" No clear speech was heard in it.\n"),
            Some(said) => s.push_str(&format!(" What is said in it:\n{}\n", said.join("\n"))),
        }
    }
    if !shown.sources.is_empty() {
        s.push_str("After it you see what the model was given beside the prompt:\n");
        for (what, n) in &shown.sources {
            match n {
                1 => s.push_str(&format!("- one picture: {what}\n")),
                n => s.push_str(&format!("- {n} pictures: frames of {what}\n")),
            }
        }
    }
    let was = made.prompt.trim();
    if !was.is_empty() && was != prompt.trim() {
        s.push_str(&format!("The result was made from an earlier wording of the prompt:\n{was}\n"));
    }
    s.push_str(&format!("What the person says about the result: {}\nThe prompt to correct:\n{}", says.trim(), prompt.trim()));
    s
}

/// The answer's parts: the prompt, and what the helper saw and took for the wish. An instruction of the person's own may
/// ask for the prompt alone.
fn read(answer: &str) -> (String, Option<String>) {
    let answer = answer.rsplit("</think>").next().unwrap_or(answer);
    let bare = |l: &str| l.trim().trim_matches(['*', '#', ' ']).to_string();
    let label = |l: &str, name: &str| bare(l).strip_prefix(name).map(bare);
    let mut notes = Vec::new();
    let mut lines = answer.lines();
    let mut prompt = None;
    while let Some(l) = lines.next() {
        if let Some(first) = label(l, "PROMPT:") {
            let rest = lines.collect::<Vec<_>>().join("\n");
            prompt = Some(format!("{first}\n{rest}"));
            break;
        }
        for (name, says) in [("SEEN:", "Saw"), ("CAUSE:", "Because of"), ("WANTED:", "Wanted")] {
            if let Some(t) = label(l, name).filter(|t| !t.is_empty() && !t.trim_end_matches('.').eq_ignore_ascii_case("none")) {
                notes.push(format!("{says}: {t}"));
            }
        }
    }
    match prompt {
        Some(p) => (words::plain(&p), (!notes.is_empty()).then(|| notes.join("\n"))),
        None => (words::plain(answer), None),
    }
}

/// H3's sound and music lines put back when the helper left them out: they were not what the person spoke of, or it
/// would have changed them.
fn whole_form(before: &str, after: String) -> String {
    let mut out = after;
    for label in ["overall_soundscape:", "non_diegetic_music:"] {
        let has = |t: &str| t.lines().any(|l| l.trim_start().starts_with(label));
        if !has(&out)
            && let Some(l) = before.lines().find(|l| l.trim_start().starts_with(label))
        {
            out = format!("{}\n{}", out.trim_end(), l.trim());
        }
    }
    out
}

/// Look at (or listen to) the result and correct the prompt.
pub(super) async fn run(
    r: &Resolved,
    lib: &Library,
    kind: PromptKind,
    job: &WordsJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Words> {
    let started = std::time::Instant::now();
    let made = job.made.as_ref().context("Open the result to look at first.")?;
    ensure!(made.file.is_file(), "The result is gone: {}", made.file.display());
    let model = r.helper(None).context(NEEDS_HELPER)?;
    let log = lib.logs().join("llama.log");
    let work = lib.words_work();
    std::fs::create_dir_all(&work)?;

    let mut shown = Shown::default();
    let mut pictures = Vec::new();
    let mut sound = None;
    match kind {
        PromptKind::MusicDescription | PromptKind::Lyrics => {
            let listen = WordsJob { task: WordsTask::DescribeSong, clip: Some(made.file.clone()), ..Default::default() };
            on(artlab_engines::Progress::new("Listening to the song", None));
            let captioner = words::model_for(r, WordsTask::DescribeSong)?;
            shown.heard = Some(words::describe_song(r, lib, &captioner, &listen, on, cancel).await?.text);
        }
        _ => {
            ensure!(
                model.mmproj.is_some(),
                "The prompt helper in use can't see pictures: its set has no vision file (Setup › Prompt helper)."
            );
            if matches!(kind, PromptKind::Picture | PromptKind::PictureEdit) {
                pictures.push(words::small_copy(&made.file, &work, 0)?);
            } else {
                let clip = words::watch(&made.file, made.part, true, &work, &log, on, cancel).await?;
                (shown.frames, shown.seconds) = (clip.pictures.len(), clip.seconds as f32);
                pictures = clip.pictures;
                sound = clip.sound;
            }
            for (k, (file, what)) in made.sources.iter().filter(|(f, _)| f.is_file()).take(SOURCES).enumerate() {
                let frames = source_frames(file, k, &work)?;
                shown.sources.push((what.clone(), frames.len()));
                for f in frames {
                    pictures.push(words::small_copy(&f, &work, pictures.len())?);
                }
            }
        }
    }

    let session = Session::start(&r.llama_server, &model, &log, on, cancel).await?;
    let answered = async {
        if let Some(s) = &sound {
            shown.said = Some(words::listen(&session, s, on, cancel).await?.unwrap_or_default());
        }
        let mut system = job.instruction.clone().filter(|t| !t.trim().is_empty()).unwrap_or_else(|| CHANGE_SEEN.into());
        if job.style_neutral {
            system.push_str(words::STYLE_NEUTRAL);
        }
        let text = ask(kind, &job.change, &job.text, made, &shown);
        let helper = r.recipe(SetModel::Helper).helper;
        let ask = Ask { system, text, pictures, temperature: 0.4, top_k: TOP_K, ..Default::default() }.with_helper(4_000, &helper);
        session.ask(&ask, on, cancel).await
    }
    .await;
    session.stop().await;
    let (text, note) = read(&answered?.text);
    ensure!(!text.is_empty(), "The helper gave an empty answer; see {}", log.display());
    let text = if matches!(kind, PromptKind::Video | PromptKind::VideoEdit) { whole_form(&job.text, text) } else { text };
    let took = started.elapsed().as_secs_f32();
    tracing::info!("changed the wording from the result in {took:.1} s");
    Ok(Words { text, note, seconds: took, ..Default::default() })
}

/// A picture as it is; of a clip its first, middle and last frame.
fn source_frames(file: &Path, k: usize, work: &Path) -> Result<Vec<PathBuf>> {
    if super::video::RefKind::of(file) != Some(super::video::RefKind::Video) {
        return Ok(vec![file.to_path_buf()]);
    }
    let secs = ffmpeg::probe(file)?.seconds;
    let mut out = Vec::new();
    for (i, at) in [Some(0.0), Some(secs / 2.0), None].into_iter().enumerate() {
        let f = work.join(format!("source-{k}-{i}.png"));
        std::fs::remove_file(&f).ok();
        ffmpeg::run_now(&ffmpeg::frame(file, at, &f)).context("reading the clip's frames")?;
        out.push(f);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::provenance::FileRef;

    fn record(file: &Path, settings: serde_json::Value, inputs: &[&Path]) {
        std::fs::write(file, b"x").unwrap();
        let mut rec = Record::new("t", "t", FileRef::of(file).unwrap(), &[], settings);
        rec.inputs = inputs.iter().map(|p| FileRef::of(p).unwrap()).collect();
        rec.write().unwrap();
    }

    #[test]
    fn a_result_tells_what_it_was_made_from() {
        let dir = tempfile::tempdir().unwrap();
        let at = |n: &str| dir.path().join(n);
        record(&at("1.png"), serde_json::json!({ "tool": "generate", "typed": "a knight", "prompt": "a knight" }), &[]);
        let m = Made::of(&at("1.png"), PromptKind::Picture).unwrap();
        assert_eq!((m.tool.as_str(), m.prompt.as_str(), m.sources.len()), ("generate", "a knight", 0));
        // Upscaled: the words are those of the version before it, the picture is the one shown.
        record(&at("2.png"), serde_json::json!({ "tool": "upscale" }), &[&at("1.png")]);
        let m = Made::of(&at("2.png"), PromptKind::Picture).unwrap();
        assert_eq!((m.file, m.tool.as_str(), m.prompt.as_str()), (at("2.png"), "generate", "a knight"));
        // An edit comes with the picture before it.
        record(&at("3.png"), serde_json::json!({ "tool": "edit", "typed": "make it night" }), &[&at("1.png")]);
        let m = Made::of(&at("3.png"), PromptKind::PictureEdit).unwrap();
        assert_eq!(m.sources, [(at("1.png"), "the picture before the edit (picture 1)".to_string())]);
        // A song's description and its lyrics.
        record(&at("s.wav"), serde_json::json!({ "tool": "generate", "words": "techno", "lyrics": "[Verse]\nla" }), &[]);
        assert_eq!(Made::of(&at("s.wav"), PromptKind::MusicDescription).unwrap().prompt, "techno");
        assert_eq!(Made::of(&at("s.wav"), PromptKind::Lyrics).unwrap().prompt, "[Verse]\nla");
        assert_eq!(Made::kind(&at("1.png")), PromptKind::Picture);
        assert_eq!(Made::kind(&at("3.png")), PromptKind::PictureEdit);
        assert_eq!(Made::kind(&at("s.wav")), PromptKind::MusicDescription);
        // Nothing is known of a picture brought in.
        std::fs::write(at("own.png"), b"x").unwrap();
        assert_eq!(Made::of(&at("own.png"), PromptKind::Picture), None);
    }

    #[test]
    fn an_extended_clip_is_looked_at_where_it_goes_on() {
        let dir = tempfile::tempdir().unwrap();
        let (clip, cut) = (dir.path().join("1.mp4"), dir.path().join("2.mp4"));
        let job = VideoJob { tool: VideoTool::Extend, words: "it stops".into(), ..Default::default() };
        record(&clip, serde_json::json!({ "tool": "extend", "job": job, "seconds_added": 5.0 }), &[]);
        record(&cut, serde_json::json!({ "tool": "finish" }), &[&clip]);
        let m = Made::of(&cut, PromptKind::Video).unwrap();
        assert_eq!((m.file, m.part, m.prompt.as_str()), (clip, Some(5.0), "it stops"));
    }

    #[test]
    fn a_changed_prompt_still_fits_its_result_and_another_doesnt() {
        let was = "A knight in worn plate armour stands in the courtyard of a ruined castle at dusk, in a comic style.";
        let m = Made { prompt: was.into(), ..Default::default() };
        assert!(m.fits(was));
        assert!(m.fits("A comic drawing of a knight in worn plate armour in the courtyard of a ruined castle at dusk."));
        assert!(!m.fits("A lighthouse on a cliff at dusk, waves crash on the rocks below."));
        assert!(!m.fits(""));
        assert!(!Made::default().fits("a knight"));
        assert!(Made { prompt: "a fox".into(), ..Default::default() }.fits("a fox"));
    }

    #[test]
    fn the_brief_tells_what_is_shown() {
        let m = Made { prompt: "a knight, comic".into(), ..Default::default() };
        let s = ask(PromptKind::Picture, " wrong style ", "a knight, comic", &m, &Shown::default());
        assert!(s.contains("The first picture is the result.") && s.contains("about the result: wrong style\n"), "{s}");
        assert!(!s.contains("earlier wording"));
        assert!(
            ask(PromptKind::Picture, "x", "a knight, ink", &m, &Shown::default())
                .contains("earlier wording of the prompt:\na knight, comic")
        );
        let clip = Shown { frames: 8, seconds: 5.2, sources: vec![("the clip before the edit".into(), 3)], ..Default::default() };
        let s = ask(PromptKind::VideoEdit, "x", "y", &m, &clip);
        assert!(
            s.contains("first 8 pictures") && s.contains("It has no sound.") && s.contains("3 pictures: frames of the clip before"),
            "{s}"
        );
        let said = Shown { said: Some(vec!["[English] Hi.".into()]), ..clip.clone() };
        assert!(ask(PromptKind::Video, "x", "y", &m, &said).contains("What is said in it:\n[English] Hi."));
        assert!(ask(PromptKind::Video, "x", "y", &m, &Shown { said: Some(vec![]), ..clip }).contains("No clear speech"));
        let song = Shown { heard: Some("a slow piano".into()), ..Default::default() };
        let s = ask(PromptKind::MusicDescription, "x", "y", &m, &song);
        assert!(s.contains("a slow piano") && !s.contains("picture"), "{s}");
        assert!(!s.contains("only the words that are sung"));
        assert!(ask(PromptKind::Lyrics, "x", "y", &m, &song).contains("only the words that are sung"));
    }

    #[test]
    fn the_answers_notes_stay_out_of_the_prompt() {
        let (p, n) = read("SEEN: a photo.\nCAUSE: none\nWANTED: \"a comic style\"\nPROMPT:\nA comic.\n[Verse]\nla");
        assert_eq!((p.as_str(), n.as_deref()), ("A comic.\n[Verse]\nla", Some("Saw: a photo.\nWanted: \"a comic style\"")));
        assert_eq!(read("**SEEN:** a photo.\n**PROMPT:** A comic."), ("A comic.".into(), Some("Saw: a photo.".into())));
        assert_eq!(read("A comic."), ("A comic.".into(), None));
    }

    #[test]
    fn lost_sound_lines_come_back() {
        let was = "integrated_multimodal_description: a\noverall_soundscape: wind\nnon_diegetic_music: none";
        assert_eq!(whole_form(was, "integrated_multimodal_description: b".into()), was.replace(": a", ": b"));
        assert_eq!(whole_form(was, was.replace("wind", "rain")), was.replace("wind", "rain"));
        assert_eq!(whole_form("a fox", "a red fox".into()), "a red fox");
    }
}
