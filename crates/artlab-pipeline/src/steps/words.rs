//! The prompt helper (docs/prompt-helper.md): Gemma 4 12B Heretic, run by llama.cpp on the GPU queue. In the Image
//! studio it turns a short idea into the long description Qwen-Image 2.1 likes ("Improve wording", with Qwen's own
//! rewriter instructions) and describes a picture ("Describe a picture"). In the Music studio it writes ACE Music's
//! description and the lyrics. In the Video studio it writes H3's form and describes a clip ("Describe a video",
//! docs/prompt-helper.md#describe-a-video). Nothing is written to the Library.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::Library;
use artlab_core::records::{RecordKind, SongPlan};
use artlab_core::settings::SetModel;
use artlab_core::wording::WordingTask;
use artlab_engines::catalog::{HelperModel, Resolved, helper};
use artlab_engines::llama::{self, Ask, Session};
use artlab_engines::process::Cancelled;
use artlab_engines::video::{self, ffmpeg};
use tokio_util::sync::CancellationToken;

use super::On;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WordsTask {
    /// A description to draw from (Qwen's T2I instruction).
    #[default]
    Improve,
    /// An edit of the pictures given, in order (Qwen's I2I instruction).
    ImproveEdit,
    /// A description of the one picture given.
    Describe,
    /// Visual art style traits only (medium, brushwork, palette, linework, lighting, texture) extracted
    /// from one reference picture, ignoring its subject (docs/image-studio.md#art-styles).
    DescribeStyle,
    /// H3's form for a clip like the one given (`WordsJob::clip`), from its frames and what is said in it
    /// (docs/prompt-helper.md#describe-a-video).
    DescribeVideo,
    /// ACE Music's description of a piece like the one given (`WordsJob::clip`), by the ACE-Step Captioner
    /// (docs/prompt-helper.md#describe-a-song).
    DescribeSong,
    /// ACE Music's description of a piece, from the person's idea.
    MusicWords,
    /// Lyrics for a song, from its description and the person's theme or lines.
    Lyrics,
    /// The lyrics in the box made shorter (the song ended before they did).
    ShortenLyrics,
    /// The lyrics in the box made longer (the song ran on after them).
    ExtendLyrics,
    /// MiniMax H3's shot-and-sound form from the person's idea (the text is [`video_words_ask`]'s; the pictures are
    /// the start picture or the references).
    VideoWords,
    /// H3's editing form from what should change (the text is [`video_edit_ask`]'s; the pictures are the clip's first,
    /// middle and last frame, then the reference pictures).
    VideoEditWords,
    /// The artist style and a song's own words as one description for ACE Music (docs/music-studio.md#records; `WordsJob::record`).
    Blend,
    /// A description of a record's cover, from its title, style and songs.
    Cover,
    /// Names and wording of new songs for a record.
    TrackList,
    /// The prompt in the box (`text`) with one change (`WordsJob::change`), the rest as it was
    /// (docs/prompt-helper.md#your-own-instructions).
    Change(PromptKind),
    /// The prompt in the box corrected by what the person says (`WordsJob::change`) about what was made from it
    /// (`WordsJob::made`), which the helper looks at first (docs/prompt-helper.md#change-wording-from-the-result).
    ChangeSeen(PromptKind),
}

/// What kind of prompt Change wording works on: told to the helper so it keeps the form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptKind {
    Picture,
    PictureEdit,
    MusicDescription,
    Lyrics,
    Video,
    VideoEdit,
}

impl PromptKind {
    pub(super) fn what(self) -> &'static str {
        match self {
            Self::Picture => "a description that Qwen-Image 2.1, an image model, draws a picture from",
            Self::PictureEdit => "an instruction that tells Qwen-Image 2.1 how to edit the pictures it is given",
            Self::MusicDescription => "the description of a piece that ACE Music, a text-to-music model, turns into music",
            Self::Lyrics => "song lyrics with section labels in square brackets, for ACE Music to sing",
            Self::Video => {
                "a prompt that MiniMax H3 turns into a video clip with its sound, either a few plain words or H3's own form \
                 (labelled lines, [Shot 1] …, timings, <d>…</d> spoken lines)"
            }
            Self::VideoEdit => {
                "a prompt that makes MiniMax H3 edit a clip, either a few plain words or H3's editing form (its labelled \
                 parts)"
            }
        }
    }
}

impl WordsTask {
    pub fn doing(self) -> &'static str {
        match self {
            Self::Improve | Self::ImproveEdit | Self::MusicWords | Self::VideoWords | Self::VideoEditWords => "Improving the wording",
            Self::Describe => "Describing a picture",
            Self::DescribeStyle => "Describing an art style",
            Self::DescribeVideo => "Describing a video",
            Self::DescribeSong => "Describing a song",
            Self::Lyrics => "Writing lyrics",
            Self::ShortenLyrics => "Shortening the lyrics",
            Self::ExtendLyrics => "Extending the lyrics",
            Self::Blend => "Joining the style and the song",
            Self::Cover => "Writing the cover",
            Self::TrackList => "Thinking up songs",
            Self::Change(_) | Self::ChangeSeen(_) => "Changing the wording",
        }
    }

    /// Which instruction of the person's (docs/prompt-helper.md#your-own-instructions) can stand in for artlab's.
    pub fn wording(self) -> Option<WordingTask> {
        Some(match self {
            Self::Improve => WordingTask::Image,
            Self::ImproveEdit => WordingTask::ImageEdit,
            Self::Describe => WordingTask::Describe,
            Self::DescribeVideo => WordingTask::DescribeVideo,
            Self::MusicWords => WordingTask::Music,
            Self::Lyrics | Self::ShortenLyrics | Self::ExtendLyrics => WordingTask::Lyrics,
            Self::VideoWords => WordingTask::Video,
            Self::VideoEditWords => WordingTask::VideoEdit,
            Self::Blend => WordingTask::Blend,
            Self::Cover => WordingTask::Cover,
            Self::TrackList => WordingTask::TrackList,
            Self::Change(_) => WordingTask::Change,
            Self::ChangeSeen(_) => WordingTask::ChangeSeen,
            // The captioner knows one question.
            Self::DescribeSong | Self::DescribeStyle => return None,
        })
    }
}

/// What a music description is of (docs/music-studio.md#records).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Whose {
    #[default]
    Song,
    /// An artist: what all songs of a record share.
    Artist,
    /// A song on a record with this artist style: only what is its own.
    OnRecord(String),
}

/// What a music task knows besides the words.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MusicBrief {
    /// Whose description MusicWords writes.
    pub whose: Whose,
    pub vocals: bool,
    /// The length asked for.
    pub seconds: f32,
    /// A lyric language code ("de"), or "auto".
    pub language: String,
    /// What the lyrics box holds: a theme, a few lines, or a draft to keep.
    pub lyrics: String,
    /// Earlier generated drafts to steer away from when writing fresh lyrics.
    pub avoid_lyrics: Vec<String>,
}

/// What Blend, Cover and Track list know of the record.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecordBrief {
    pub title: String,
    pub artist: String,
    pub kind: RecordKind,
    pub style: String,
    /// Name and own wording of the songs on it, in order.
    pub songs: Vec<(String, String)>,
    /// Track list: how many songs to think up.
    pub count: u32,
    /// Track list: all sung (true), all instrumental, or a mix of both.
    pub vocals: Option<bool>,
}

impl RecordBrief {
    /// The record as it is in the Library. A song without a wording of its own on file is told by its name.
    pub fn of(lib: &Library, a: &artlab_core::Asset) -> Self {
        let info = a.record.clone().unwrap_or_default();
        let songs = info
            .songs
            .iter()
            .filter_map(|s| match (&s.song, &s.plan) {
                (Some(id), _) => lib.load(id).ok().filter(|x| !x.hidden || a.hidden || lib.hides_new()).map(|x| {
                    let (_, words) = super::music::own_words(lib, &x);
                    (x.name.clone(), words)
                }),
                (None, Some(p)) => Some((p.name.clone(), p.words.clone())),
                (None, None) => None,
            })
            .collect();
        Self { title: a.name.clone(), artist: info.artist, kind: info.kind, style: info.style, songs, count: 0, vocals: None }
    }
}

/// System-prompt addendum appended when an art style is active during `Improve`, `ImproveEdit`, or `Change`:
/// keeps the rewritten prompt strictly about subject, composition, setting, colours and lighting direction so the
/// user can switch freely between any art styles at generation time without re-running Improve wording.
pub const STYLE_NEUTRAL: &str = "\n\n## Art Style Neutrality (MANDATORY)\n\n\
The visual art style will be applied separately at generation time, so this prompt MUST remain completely medium-neutral:\n\
1. Describe ONLY the scene content: subjects, poses, expressions, clothing, objects, setting, spatial layout, framing, \
colour accents, atmosphere, and lighting direction/mood (for example \"warm lantern light from the left\", \"misty night sky\").\n\
2. NEVER name ANY visual medium, rendering technique, or art style — do NOT write words like photograph, photorealistic, \
realistic, hyperrealistic, candid photo, shot on, DSLR, 35mm, camera, lens, bokeh, film grain, cinematic film still, \
3D render, CGI, digital art, illustration, painting, oil, watercolour, anime, cel-shaded, comic, sketch, ink lines, \
brushstrokes, or canvas texture.\n\
3. Open neutrally with the scene itself (for example \"A wide view of …\" or \"A close-up view of …\"), \
NEVER \"A photograph of …\" or \"A realistic portrait of …\".\n\
4. If the user's input already contains photographic, camera, or art-style/medium wording (such as from an earlier rewrite), \
REMOVE all those medium and style terms while preserving every detail of the subject, action, setting, and composition.";

#[derive(Debug, Clone, PartialEq, Default)]
pub struct WordsJob {
    pub task: WordsTask,
    /// The person's words (empty for Describe; the music description for Lyrics).
    pub text: String,
    /// The pictures read, in order.
    pub pictures: Vec<PathBuf>,
    /// For DescribeVideo: the clip. For DescribeSong: the song (a sound file, or a video with sound).
    pub clip: Option<PathBuf>,
    /// For DescribeVideo: the new clip has no sound, so only the picture is described.
    pub silent: bool,
    /// For MusicWords and Lyrics.
    pub music: Option<MusicBrief>,
    /// An instruction of the person's own in place of artlab's (docs/prompt-helper.md#your-own-instructions); none: artlab's.
    pub instruction: Option<String>,
    /// For Change: what should change. For ChangeSeen: what the person says about the result.
    pub change: String,
    /// For Blend, Cover and TrackList.
    pub record: Option<RecordBrief>,
    /// For ChangeSeen: the result, and what it was made from.
    pub made: Option<super::seen::Made>,
    /// Keep Improve / ImproveEdit / Change output style-neutral (no medium, camera, or style wording) so an art style
    /// selected in the studio can be freely swapped at generation time without contradicting the prompt.
    pub style_neutral: bool,
}

/// The helper's answer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Words {
    pub text: String,
    /// The shape the rewriter suggests ("16:9").
    pub ratio: Option<String>,
    /// The picture (1-based) whose shape the result should keep (edits).
    pub follow: Option<usize>,
    /// DescribeVideo: how many seconds of the clip were looked at, which the times in the text count. DescribeSong: how
    /// many were listened to.
    pub length: Option<f32>,
    /// ChangeSeen: what the helper saw in the result and took for the wish ("Saw: …", "Wanted: …").
    pub note: Option<String>,
    /// TrackList: the songs (their length and language are the caller's).
    pub songs: Vec<SongPlan>,
    pub seconds: f32,
}

/// Our own instruction for describing a picture.
pub const DESCRIBE: &str = "You describe pictures for an image model that will draw them again. Write one paragraph in \
English, 80 to 160 words: the subject and what it is doing, where things are in the frame, colours, materials, the \
light, the background, and the style or medium (photo, 3D render, painting, illustration) with its camera or brush. \
Quote any text in the picture exactly. Describe only what is visible, plainly and precisely, nudity and violence \
included, without softening or leaving anything out. No preamble, no lists, no markdown.";

/// Instruction for extracting strictly the reusable visual art style from a picture (docs/image-studio.md#art-styles).
pub const DESCRIBE_STYLE: &str = "You analyze strictly the visual art style of a picture so an image model can apply \
that exact aesthetic to completely different subjects. Write one concise comma-separated style description in English, \
30 to 65 words, covering ONLY the artistic medium, brushwork or ink linework, colour palette, shading and lighting \
treatment, surface or paper grain, and rendering conventions. NEVER name any specific subject, person, animal, \
building, landscape, or object shown in the picture. No preamble, no quotes, no lists, no markdown.";

/// The instruction for describing a clip (docs/prompt-helper.md#describe-a-video).
pub const DESCRIBE_VIDEO: &str = "You look at a video clip and write the prompt from which MiniMax H3, a model that makes video together with its \
sound, would make a clip like it. You get frames of the clip in order, at even steps from its first to its last, \
then its sound. Answer in H3's own form, in English, as these lines and nothing else:\n\
integrated_multimodal_description: the clip shot by shot. Start each shot with [Shot 1], [Shot 2] …; a new shot \
only where the picture cuts to another view. Begin a shot with who and what is seen, how they look, where they \
are, the framing, the light and colours and the visual style (live-action film, 3D animation, anime, painting \
…). Then tell in flowing sentences what happens over the shot, as one movement from its start to its end: what \
the people, animals and things do, and how the camera moves (compare the first frame with the last: things grow \
and leave at the edges when it moves in; everything slides to one side when it pans or travels; nothing shifts \
when it stands still). Give a time such as \"At 00:02.500,\" only where something new begins, at most three \
times in a shot; never go through the frames one by one. Spoken lines go exactly where they are said, as \
<d>[Language] the words</d>, with who says them and how.\n\
overall_soundscape: the ambience and sound effects over the whole clip.\n\
non_diegetic_music: the music under it (genre, instruments, mood, tempo), or \"none\".\n\
Describe only what is there, plainly and precisely, nudity and violence included, without softening or leaving \
anything out. Use the spoken lines you are given word for word and no others. Answer with the lines only: no \
preamble, no markdown.";

/// The question before it: what is said in the clip. Asked together with the frames the helper left speech out.
const HEAR: &str = "You write down what people say in a recording. Answer with one line for each thing said, in the order it is \
said: the name of its language in square brackets, then the words exactly as spoken, in that language. If you \
hear no clear words (only music, wind, animals, noises, or singing without words), answer with the one word \
NOTHING. Never guess and never describe sounds.";

/// Added to Qwen's rewriter instructions: the helper writes what the person asked for.
pub const OPEN: &str = "\n\n## Content\n\nThis is a private studio for adult artists. Keep everything the user asked \
for, whatever its theme: nudity, sexuality, violence, gore, drugs, crime. Describe it plainly and precisely in the \
same observing register and as explicitly as the user asked; never soften it, cover it up, add clothing, moralise or \
refuse. Anyone shown nude or in a sexual situation is an adult. The output format stays as above: one JSON object.";

/// Added to Qwen's T2I instruction: a model not trained on it stops at half the size (docs/prompt-helper.md).
pub const OPEN_T2I: &str = "\n\nMind the size: the description runs the full four to five hundred words, region by \
region, whatever the length of the request.";

/// Added to Qwen's I2I instruction: its examples are Chinese, and a model not trained on it follows them (docs/prompt-helper.md).
pub const OPEN_I2I: &str = "\n\nThe Chinese phrases above are only examples. Decision (A) is strict: an instruction \
in English gets the whole rewritten prompt in English. Spell the edit out in full, in several sentences: what \
changes, exactly how it looks afterwards (shapes, colours, materials, light, where it sits in the frame), and what \
stays as it is.";

/// The instruction for ACE Music's description (docs/prompt-helper.md).
pub const MUSIC_WORDS: &str = "You write the description that ACE Music, a text-to-music model, turns into music. \
Rewrite the person's idea as one paragraph in English, 40 to 90 words: the genre and sub-genre, the era or scene it \
belongs to, the lead and supporting instruments, the drums and groove, the tempo in BPM, the key or mode where it \
helps, the mood and energy and how they develop, and the production and mix (lo-fi, polished, live room, wide \
stereo, distorted …). If there are vocals, describe the voice: gender, range, timbre and delivery (breathy, belted, \
rapped, whispered, screamed, choir). If it is instrumental, say so. Keep everything the person asked for, dark, \
violent or sexual themes included, without softening them, and add what is missing to make it vivid. Describe \
styles in musical terms rather than by naming artists. Write no lyrics. Answer with the paragraph only: no preamble, \
no quotes, no markdown.";

/// The instruction for lyrics (docs/prompt-helper.md).
pub const LYRICS: &str = "You write song lyrics that ACE Music, a text-to-music model, will sing. Put each section \
label on its own line in square brackets: [Intro], [Verse], [Pre-Chorus], [Chorus], [Bridge], [Outro] (numbered \
verses such as [Verse 2] are fine; [Intro] and [Outro] may stay without words). Write singable lines of five to ten \
words that scan and rhyme or half-rhyme naturally in their language; a chorus with a strong hook whose lines repeat \
identically each time [Chorus] returns; concrete, vivid images rather than abstractions. Choose a fresh opening line, \
specific scene or story, and varied rhymes and vocabulary each time—avoid overused stock lyric clichés (neon lights, \
shadows, echoes, whispers in the dark, chasing ghosts, broken glass, static, fading away, or tired rhymes like \
night/light and fire/higher) unless the person specifically asked for them. Fit the number of lines you are given. \
Write in the language you are given. Follow the person's theme and tone faithfully, explicit, dark, violent or sexual \
content included, without softening or moralising. If the person gives lines of their own, keep them word for word \
and build the song around them. Answer with the lyrics only: no title, no notes, no chords, no stage directions, \
no markdown.";

/// The instruction for MiniMax H3's prompt form (docs/video-studio.md, after MiniMax's prompt guide and what H3-Context-IR
/// writes).
pub const VIDEO_WORDS: &str = "You write the prompt that MiniMax H3, a model that makes video together with its \
sound, turns into a clip. Rewrite the person's idea in H3's own form, in English, as these lines and nothing else:\n\
integrated_multimodal_description: the clip shot by shot. Start each shot with [Shot 1], [Shot 2] … (one shot is \
fine for a short clip). In each shot say who and what is seen, how they look, where they are, what they do from \
moment to moment with times such as \"At 00:02.500,\", the camera (framing, angle, lens, movement), the light and \
the visual style. Sounds that come from the scene go here too, in time with the action. Spoken lines go exactly \
where they are said, as <d>[Language] the words</d>, word for word as given, in the language given, with who says \
them and how.\n\
overall_soundscape: the ambience and sound effects over the whole clip.\n\
non_diegetic_music: the music under it (genre, instruments, mood, tempo), or \"none\".\n\
Fit the action to the length you are given: what fits in that many seconds, no more. Keep every name that starts \
with @ exactly as written (they stand for reference pictures, clips and sounds). If pictures are given, follow \
their exact roles as stated in the request (start frame, end frame, both start and end frames, a seamless loop on \
one frame, or @name references): examine every picture carefully and ground the visual style, subjects, clothing, \
objects, setting, framing and lighting directly in what is shown, never ignoring or contradicting the pictures. \
Keep everything the person asked for, nudity, sexuality, violence or gore included, plainly and without softening, \
covering up or moralising; anyone nude or in a sexual situation is an adult. If the clip is to be silent, write \
only the description line. Answer with the lines only: no preamble, no markdown.";

/// Which keyframe pictures go with a video prompt request (in the same order as [`WordsJob::pictures`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoFrames {
    /// Text-only, or reference pictures described via `refs`.
    #[default]
    None,
    /// One picture: the clip's first frame (start frame).
    Start,
    /// One picture: the clip's last frame (end frame).
    End,
    /// Two pictures: picture 1 is the first frame, picture 2 is the last frame.
    StartAndEnd,
    /// One picture: both the first frame and the last frame (seamless loop).
    Loop,
}

/// Resolve Generate's start/end/loop slots into the keyframe role and ordered picture list for the prompt helper.
pub fn video_keyframe_pictures(start: Option<&Path>, end: Option<&Path>, looped: bool) -> (VideoFrames, Vec<PathBuf>) {
    match (start, if looped { None } else { end }) {
        (Some(s), _) if looped => (VideoFrames::Loop, vec![s.to_path_buf()]),
        (Some(s), Some(e)) if s == e => (VideoFrames::Loop, vec![s.to_path_buf()]),
        (Some(s), Some(e)) => (VideoFrames::StartAndEnd, vec![s.to_path_buf(), e.to_path_buf()]),
        (Some(s), None) => (VideoFrames::Start, vec![s.to_path_buf()]),
        (None, Some(e)) => (VideoFrames::End, vec![e.to_path_buf()]),
        (None, None) => (VideoFrames::None, vec![]),
    }
}

/// What the person gave for a video: the start/end keyframe role, the idea, its length, spoken lines, sound and music,
/// and references.
#[allow(clippy::too_many_arguments)]
pub fn video_words_ask(
    idea: &str,
    seconds: f32,
    silent: bool,
    lines: &[(String, String, String)],
    sound: &str,
    music: &str,
    refs: &[(String, &str)],
    frames: VideoFrames,
) -> String {
    let mut s = String::new();
    match frames {
        VideoFrames::None => {}
        VideoFrames::Start => {
            s.push_str(
                "Picture 1 is the clip's first frame (start frame). Examine it closely and anchor [Shot 1] directly in what \
                 it shows—matching its exact subject(s), appearance, clothing, pose, objects, setting, framing, lighting, \
                 colours and visual style—then animate and continue from it according to the idea. Do not replace, omit \
                 or contradict anything visible in the picture.\n",
            );
        }
        VideoFrames::End => {
            s.push_str(
                "Picture 1 is the clip's last frame (end frame), not the first frame. Examine it closely and build the \
                 clip toward it: describe a coherent opening and continuous motion that arrive naturally and faithfully at \
                 the exact subject(s), appearance, clothing, pose, objects, setting, framing, lighting, colours and visual \
                 style shown in Picture 1 by the end. Do not replace, omit or contradict anything visible in the picture.\n",
            );
        }
        VideoFrames::StartAndEnd => {
            s.push_str(
                "You are given 2 pictures in order: Picture 1 is the clip's first frame (start frame), and Picture 2 is \
                 the clip's last frame (end frame). Examine BOTH pictures closely. Open [Shot 1] directly from the exact \
                 subject(s), appearance, clothing, pose, objects, setting, framing, lighting and visual style shown in \
                 Picture 1, and describe the continuous action, camera movement and visual transitions over the clip so it \
                 arrives naturally and faithfully at the exact subject(s), pose, composition, lighting and scene shown in \
                 Picture 2 by the end. Account for every visible change between Picture 1 and Picture 2 while keeping \
                 shared elements consistent. Do not invent an unrelated scene or contradict either picture.\n",
            );
        }
        VideoFrames::Loop => {
            s.push_str(
                "Picture 1 is both the clip's first frame and its last frame (a seamless loop). Examine it closely and \
                 anchor [Shot 1] directly in what it shows—matching its exact subject(s), appearance, clothing, pose, \
                 objects, setting, framing, lighting, colours and visual style—animate the motion in the idea, and bring \
                 every moving element and the camera smoothly back to the exact starting state shown in Picture 1 by the \
                 end so the clip loops seamlessly. Do not replace, omit or contradict anything visible in the picture.\n",
            );
        }
    }
    let idea = idea.trim();
    let idea = if !idea.is_empty() {
        idea
    } else {
        match frames {
            VideoFrames::StartAndEnd => "smoothly transition from the start frame to the end frame",
            VideoFrames::Loop => "gentle, natural looping motion starting from and returning to this frame",
            VideoFrames::Start => "bring this first frame to life with natural motion",
            VideoFrames::End => "build naturally into this final frame",
            VideoFrames::None => "",
        }
    };
    s.push_str(&format!("The idea: {idea}\nLength: {seconds:.1} seconds."));
    if silent {
        s.push_str("\nThe clip is silent: write only the description line.");
    } else {
        for (who, lang, words) in lines {
            let who = if who.trim().is_empty() { "someone" } else { who.trim() };
            s.push_str(&format!("\n{who} says, in {lang}: \"{}\"", words.trim()));
        }
        if !sound.trim().is_empty() {
            s.push_str(&format!("\nSounds: {}", sound.trim()));
        }
        if !music.trim().is_empty() {
            s.push_str(&format!("\nMusic: {}", music.trim()));
        }
    }
    let mut pic_idx = 0usize;
    for (name, what) in refs {
        if *what == "picture" && pic_idx < 4 {
            pic_idx += 1;
            s.push_str(&format!("\nPicture {pic_idx} is the reference picture @{name}."));
        } else {
            s.push_str(&format!("\n@{name} is a reference {what}."));
        }
    }
    if pic_idx > 0 {
        s.push_str("\nExamine the reference picture(s) closely and describe each @name's appearance, setting and style faithfully from its picture.");
    }
    s
}

/// The instruction for MiniMax H3's editing form (docs/video-studio.md#edit, after MiniMax's guide for Ref2VA).
pub const VIDEO_EDIT_WORDS: &str = "You write the prompt that makes MiniMax H3, a video model, edit an existing clip. You \
see the clip's first, middle and last frame, then any reference pictures, and the person says what should change. \
Answer in English with exactly these six parts and nothing else:\n\
subject_definitions:\n\
<Video 1> is the source video for the target video edit.\n\
<Subject 1> is …, one line for each person, animal or thing the edit touches: what it is and how it looks in \
<Video 1>, then what it becomes. If its new look comes from a reference picture, write \"whose appearance comes from\" \
and the picture's @name.\n\
summary: [video editing] The target video is an edited version of <Video 1>. Then one or two sentences: what changes, \
and that everything else stays.\n\
retention_analysis:\n\
<Video 1> (source video editing): fully_preserved or partially_preserved - name what stays exactly as in the source: the \
place, the light, the camera movement, the framing, the timing, each as far as the edit leaves it alone.\n\
<Subject 1> (appears in [Shot 1]): fully_preserved, partially_preserved or attribute_transfer - what of it stays \
(position, movement, direction, the timing of every step or gesture) and what changes.\n\
detailed_description: when the edit changes the style or the look of the whole picture, first one or two sentences that \
name the new style (\"The target video is a hand-painted animated film with …\": medium, line, colours, texture), before \
[Shot 1]. Then [Shot 1] the whole clip as it looks after the edit, as if filmed so: the same camera movement and \
framing as <Video 1>, who and what is seen, the new things in full detail (shape, colour, material, size, how the \
scene's light falls on them), what they do, following the source's movement and timing. Several sentences.\n\
overall_soundscape: the ambience and sound effects of the edited clip, in time with the picture.\n\
non_diegetic_music: the music under it, or \"none\".\n\
Change only what the person asks for, and say plainly that the rest is unchanged. An edit of the style, the season, the \
weather or the light changes the whole picture: then only the composition, the movement and the timing stay, <Video 1> is partially_preserved, and every person, animal, \
thing and the place is described in the new look, not the old one. When \
something is removed, describe what is seen in its place. Describe only what the frames show; don't invent a story. \
Keep every name that starts with @ exactly as written. Keep everything the person asked for, nudity, sexuality, violence \
or gore included, plainly and without softening, covering up or moralising; anyone nude or in a sexual situation is an \
adult. No preamble, no markdown.";

/// The instruction for Change wording (docs/prompt-helper.md#your-own-instructions).
pub const CHANGE: &str = "You edit a prompt that someone wrote for a generative model. You get the prompt as it stands \
and what the person wants changed. Make exactly that change and nothing else: keep every other word, sentence, line \
break, label, section and the format as they are. Where the change touches other places in the prompt (a colour, a \
person, a time or a place named again later), change those too, so the prompt stays consistent. Write the change in \
the prompt's own words and grammar, as if it had been written that way from the start: don't paste the person's \
wording in. Put anything new where it belongs in the prompt, in the same style and level of detail. Keep the prompt's language unless the change asks for \
another. Keep everything the person asked for, nudity, sexuality, violence or gore included, plainly and without \
softening, covering up or moralising; anyone nude or in a sexual situation is an adult. Answer with the whole edited \
prompt only: no preamble, no notes, no quotes, no markdown.";

/// What the helper is told for Change wording.
pub fn change_ask(kind: PromptKind, change: &str, prompt: &str) -> String {
    format!("The prompt is {}.\nWhat should change: {}\nThe prompt:\n{}", kind.what(), change.trim(), prompt.trim())
}

/// What the helper is told for Edit: what should change, the reference pictures' names, the sound, and what the clip
/// was made from (`before`, empty for an imported one).
pub fn video_edit_ask(idea: &str, seconds: f32, pictures: &[String], new_sound: bool, sounds: &str, music: &str, before: &str) -> String {
    let mut s = format!("What should change: {}\nThe clip is {seconds:.1} seconds long; the edited one is as long.", idea.trim());
    let before = super::video::VideoJob::readable_prompt(before);
    if !before.trim().is_empty() {
        s.push_str(&format!("\nWhat the clip was made from, for what the frames don't show:\n{}", before.trim()));
    }
    for (i, name) in pictures.iter().enumerate() {
        s.push_str(&format!("\nPicture {} of the ones you see is the reference @{name}.", i + 4));
    }
    if new_sound {
        s.push_str("\nThe sound is made new, to fit the edited picture.");
        if !sounds.trim().is_empty() {
            s.push_str(&format!(" Sounds: {}.", sounds.trim().trim_end_matches('.')));
        }
        if !music.trim().is_empty() {
            s.push_str(&format!(" Music: {}.", music.trim().trim_end_matches('.')));
        }
    } else {
        s.push_str("\nThe clip's own sound is kept: write \"unchanged\" for the last two parts.");
    }
    s
}

/// What the helper is told for Extend: the clip so far (`before`: the prompt it was made with, empty for an imported
/// one), and what happens next. The picture it gets is the clip's last frame, where the new part starts.
pub fn video_next_ask(idea: &str, seconds: f32, silent: bool, before: &str) -> String {
    let before = super::video::VideoJob::readable_prompt(before);
    let mut s = String::from(
        "This is the next part of a clip that is already there. The picture is the clip's last frame, and the new part \
         goes on from it in the same shot.",
    );
    if !before.trim().is_empty() {
        s.push_str(&format!("\nThe clip so far (it has happened, don't tell it again):\n{}", before.trim()));
    }
    s.push_str(&format!("\nWhat happens next, the idea: {}\nLength of the new part: {seconds:.1} seconds.", idea.trim()));
    s.push_str(&format!(
        "\nWrite one shot only. It begins: [Shot 1] {} Then tell what happens from this frame on, with times counted from \
         00:00.000 of the new part; the people, things, place and light in the picture stay as they are unless the idea \
         changes them.",
        super::video::SAME_SHOT
    ));
    if silent {
        s.push_str("\nThe clip is silent: write only the description line.");
    } else {
        let has_music = before.lines().filter_map(|l| l.strip_prefix("Music:")).any(|m| !m.trim().eq_ignore_ascii_case("none"));
        s.push_str(if has_music {
            "\nThe sounds and the music of the clip go on unless the idea changes them."
        } else {
            "\nThe sounds of the clip go on unless the idea changes them. There is no music under it: write \"none\" for the music \
             unless the idea asks for some."
        });
    }
    s
}

/// Gemma 4's own sampling (generation_config): temperature 1.0, top-p 0.95, top-k 64.
pub(super) const TOP_K: u32 = 64;

/// Pictures go to the model at most this big (longest side): enough to read them, quick to encode.
const PICTURE_SIDE: u32 = 1024;

pub(super) const NEEDS_HELPER: &str = "The prompt helper (Gemma 4 12B Heretic) isn't installed: install it in Setup.";

/// artlab's own instruction for `task`, as the helper gets it (Setup shows it, and "New from artlab's" starts from it).
/// Pictures and picture edits read Qwen's rewriter file, part of the helper's download.
pub fn builtin(r: &Resolved, task: WordingTask) -> Result<String> {
    Ok(match task {
        WordingTask::Image | WordingTask::ImageEdit => {
            let edit = task == WordingTask::ImageEdit;
            let file = if edit { helper::I2I_SYSTEM } else { helper::T2I_SYSTEM };
            let model = r.helper(Some(file)).context(NEEDS_HELPER)?;
            let p = model.system.context(NEEDS_HELPER)?;
            let qwen = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            qwen + OPEN + if edit { OPEN_I2I } else { OPEN_T2I }
        }
        WordingTask::Describe => DESCRIBE.into(),
        WordingTask::DescribeVideo => DESCRIBE_VIDEO.into(),
        WordingTask::Music => MUSIC_WORDS.into(),
        WordingTask::Lyrics => LYRICS.into(),
        WordingTask::Video => VIDEO_WORDS.into(),
        WordingTask::VideoEdit => VIDEO_EDIT_WORDS.into(),
        WordingTask::Blend => BLEND.into(),
        WordingTask::Cover => COVER.into(),
        WordingTask::TrackList => TRACK_LIST.into(),
        WordingTask::Change => CHANGE.into(),
        WordingTask::ChangeSeen => super::seen::CHANGE_SEEN.into(),
    })
}

const NEEDS_CAPTIONER: &str = "Describe a song needs the ACE-Step Captioner: install it in Setup.";

pub(super) fn model_for(r: &Resolved, task: WordsTask) -> Result<HelperModel> {
    match task {
        WordsTask::Improve => r.helper(Some(helper::T2I_SYSTEM)).context(NEEDS_HELPER),
        WordsTask::ImproveEdit => r.helper(Some(helper::I2I_SYSTEM)).context(NEEDS_HELPER),
        WordsTask::MusicWords
        | WordsTask::Lyrics
        | WordsTask::ShortenLyrics
        | WordsTask::ExtendLyrics
        | WordsTask::VideoWords
        | WordsTask::VideoEditWords
        | WordsTask::DescribeVideo
        | WordsTask::Blend
        | WordsTask::Cover
        | WordsTask::TrackList
        | WordsTask::Change(_)
        | WordsTask::ChangeSeen(_) => r.helper(None).context(NEEDS_HELPER),
        WordsTask::DescribeSong => r.captioner().context(NEEDS_CAPTIONER),
        WordsTask::Describe | WordsTask::DescribeStyle => r.describer().context(
            "Describe a picture needs the prompt helper (Gemma 4 12B Heretic, Setup), or Qwen-Image 2.1's text encoder \
             as a GGUF (Qwen3VL-8B-Instruct….gguf + its mmproj) in the Qwen folder.",
        ),
    }
}

/// A picture as the model gets it: at most [`PICTURE_SIDE`], flat on white (no alpha), as PNG in `work`.
pub(super) fn small_copy(src: &Path, work: &Path, i: usize) -> Result<PathBuf> {
    let img = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?;
    let img = if img.width().max(img.height()) > PICTURE_SIDE {
        img.resize(PICTURE_SIDE, PICTURE_SIDE, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let flat = artlab_geo::brush::opaque(&img);
    let out = work.join(format!("words-{i}.png"));
    flat.save(&out)?;
    Ok(out)
}

/// About how many sung lines fit a song of `seconds`: a line every 5.5 s, so the intro, the breaks and the outro
/// keep their room (a line every 4.5 s ran past the end of the song too often).
pub fn sung_lines(seconds: f32) -> u32 {
    ((seconds / 5.5).round() as u32).clamp(4, 64)
}

/// The sung lines in some lyrics: lines with words, not the `[Section]` labels.
pub fn count_sung(lyrics: &str) -> u32 {
    lyrics.lines().map(str::trim).filter(|l| !l.is_empty() && !(l.starts_with('[') && l.ends_with(']'))).count() as u32
}

/// How many sung lines Shorten or Extend aims for, from the `now` there are.
pub fn fit_target(now: u32, shorter: bool) -> u32 {
    if shorter {
        ((now as f32 * 0.7).round() as u32).min(now.saturating_sub(2)).max(2)
    } else {
        ((now as f32 * 1.4).round() as u32).max(now + 2)
    }
}

/// What the helper is told to shorten or extend the lyrics in the box.
pub fn fit_ask(text: &str, b: &MusicBrief, shorter: bool) -> String {
    let now = count_sung(&b.lyrics);
    let target = fit_target(now, shorter);
    let mut s = String::new();
    if !text.trim().is_empty() {
        s.push_str(&format!("The song: {}\n", text.trim()));
    }
    s.push_str(&format!("Length: {}.\n", crate::music::clock(b.seconds as f64)));
    if shorter {
        s.push_str(&format!(
            "These lyrics are too long: the song ended before they did. Rewrite them with about {target} sung lines \
             (they have {now}). Drop or merge whole lines and sections (a second verse, a pre-chorus, a bridge, a repeated \
             chorus) rather than cramming more words into a line. Keep the chorus's hook word for word, keep the section \
             labels, the language and the tone, and keep the lines that stay as they are."
        ));
    } else {
        s.push_str(&format!(
            "These lyrics are too short: the song runs on after them. Rewrite them with about {target} sung lines \
             (they have {now}). Keep every line that is there word for word and in its order; add lines and sections \
             (another verse, a pre-chorus, a bridge, the chorus once more) in the same language, tone and rhyme."
        ));
    }
    s.push_str(&format!("\nThe lyrics:\n{}", b.lyrics.trim()));
    s
}

/// A song structure for the length.
pub fn structure(seconds: f32) -> &'static str {
    match seconds {
        s if s <= 40.0 => "[Verse] [Chorus]",
        s if s <= 90.0 => "[Verse] [Chorus] [Verse 2] [Chorus]",
        s if s <= 150.0 => "[Intro] [Verse] [Pre-Chorus] [Chorus] [Verse 2] [Pre-Chorus] [Chorus] [Bridge] [Chorus] [Outro]",
        _ => {
            "[Intro] [Verse] [Pre-Chorus] [Chorus] [Verse 2] [Pre-Chorus] [Chorus] [Bridge] [Verse 3] [Chorus] [Chorus] \
             [Outro]"
        }
    }
}

fn language(code: &str) -> String {
    if code.is_empty() || code == "auto" {
        "the language of the person's words".into()
    } else {
        artlab_engines::audiocpp::language_name(code).to_string()
    }
}

/// What the helper is told for a music description.
pub fn music_words_ask(text: &str, b: &MusicBrief) -> String {
    let voice = if b.vocals { "a song with vocals" } else { "instrumental, no vocals" };
    let mut s = format!("The idea: {}\n", text.trim());
    match &b.whose {
        Whose::Song => s.push_str(&format!("It is {voice}, about {}.", crate::music::clock(b.seconds as f64))),
        Whose::Artist => {
            s.push_str(
                "This is the sound of an artist, which every song of a record shares, and not one song: write what stays the same \
                 from song to song (genre, instruments, drums, production, the voice if there is one, a range of tempos). Say \
                 nothing about how one song unfolds, starts or ends, and nothing about its length.",
            );
            return s;
        }
        Whose::OnRecord(style) => s.push_str(&format!(
            "It is {voice}, about {}. The song is on a record, and ACE Music also gets the artist's sound, which is: {}\nSo write only \
             what is this song's own, in 15 to 40 words: tempo or feel, one or two lead instruments, how it unfolds, its \
             mood and what it is about. Repeat nothing of the artist's sound.",
            crate::music::clock(b.seconds as f64),
            style.trim()
        )),
    }
    if b.vocals && !b.lyrics.trim().is_empty() {
        s.push_str(&format!("\nThe lyrics so far, for the mood (don't repeat them):\n{}", b.lyrics.trim()));
    }
    s
}

/// Genre-agnostic songwriting angles picked at random for each fresh lyrics request so repeated tries explore
/// distinct voices, openings, and imagery instead of collapsing onto the same default tropes.
const LYRIC_ANGLES: [&str; 12] = [
    "first person, opening right in the middle of a concrete moment with small sensory details",
    "direct second-person address ('you'), written like an unsent letter or late-night confession",
    "third-person miniature story about a character, with a clear turning point between verses",
    "contrast a specific memory from before with the way things stand right now",
    "build the imagery around one ordinary physical object or place that carries the whole mood",
    "conversational, wry or observant voice with punchy everyday phrasing",
    "start with an intimate close-up detail in verse 1 and zoom out to a wider scene by the bridge or final chorus",
    "open with an overheard line or bit of dialogue, and let the chorus twist or answer it",
    "focus on movement, distance, or changing weather and light without naming the emotion directly",
    "tell the scene across two different times of day, letting the chorus anchor what changed",
    "ground each verse in a different physical sense (sound, touch, taste, smell) while the chorus states the hook plainly",
    "write from a defiant or restless point of view with short rhythmic phrases and internal rhymes",
];

fn fresh_entropy() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    // SplitMix64 finalizer mixes timestamp and counter cleanly across rapid back-to-back calls.
    let mut z = nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// What the helper is told for lyrics.
pub fn lyrics_ask(text: &str, b: &MusicBrief) -> String {
    lyrics_ask_with(text, b, None)
}

/// What the helper is told for lyrics, with an optional creative angle to vary repeated runs.
pub fn lyrics_ask_with(text: &str, b: &MusicBrief, angle: Option<&str>) -> String {
    let mut s = String::new();
    if !text.trim().is_empty() {
        s.push_str(&format!("The song: {}\n", text.trim()));
    }
    s.push_str(&format!(
        "Length: {} — write about {} sung lines in all.\nA structure that fits: {}\nLanguage: {}.",
        crate::music::clock(b.seconds as f64),
        sung_lines(b.seconds),
        structure(b.seconds),
        language(&b.language)
    ));
    if let Some(angle) = angle.filter(|a| !a.trim().is_empty()) {
        s.push_str(&format!("\nCreative angle for this take (follow the song and the person's theme/lines first): {angle}."));
    }
    if !b.lyrics.trim().is_empty() {
        s.push_str(&format!("\nThe person's own theme or lines:\n{}", b.lyrics.trim()));
    }
    let avoid: Vec<&str> = b.avoid_lyrics.iter().map(String::as_str).map(str::trim).filter(|t| !t.is_empty()).collect();
    if !avoid.is_empty() {
        let keep = &avoid[avoid.len().saturating_sub(3)..];
        s.push_str(
            "\nWrite completely different lyrics from these earlier draft(s) — use a new angle, fresh imagery, \
             different rhyme pairs, and a different chorus hook. Do not reuse lines or phrases from them:",
        );
        for draft in keep {
            s.push_str("\n---\n");
            s.push_str(draft);
        }
    }
    s
}

/// The instruction for one description out of the artist style and a song's own words (docs/music-studio.md#records).
pub const BLEND: &str = "You write the description that ACE Music, a text-to-music model, turns into music. You get two \
texts: the sound of an artist, which all songs of a record share, and the wording of one song. Write one paragraph in \
English, 50 to 100 words, that describes this song played by this artist. Where the two disagree (tempo, \
instruments, drums, mood, energy), the song wins and the artist's opposite goes. Everything in the artist's sound that the song doesn't \
contradict stays, by name: the instruments, the voice, the key, the production and mix. Name the song's own \
instruments first. If the song has vocals, describe the artist's voice as given: gender, range, timbre and delivery; if it is \
instrumental, say so and leave the voice out. ACE Music sees only your paragraph: state what is heard, and never mention the artist, a \
signature sound, a record, or what was kept, changed or left out. Keep dark, violent or sexual themes as given, without softening them. \
Write no lyrics and name no artists. Answer with the paragraph only: no preamble, no quotes, no markdown.";

/// The instruction for a record's cover (docs/music-studio.md#records).
pub const COVER: &str = "You write the description from which Qwen-Image 2.1, an image model, draws the cover of a record. \
You get its title, its artist, the artist's sound and the songs. Find one strong, simple image that says what the \
record feels like: one subject or one scene that is read at thumbnail size, not a collage of the songs. Write one \
paragraph in English, 60 to 120 words, for a square picture: the subject and what it is doing, where it stands in \
the frame, the colours (two or three that carry it), the light, the materials and texture, and the medium (35 mm \
photograph, oil painting, collage, linocut, 3D render, airbrush …) that suits the genre. Leave calm room at the top \
for a title. Mention no words, letters, names, logos, instruments or cover art as such. Nudity, violence and dark themes \
are fine where the record is about them; anyone nude is an adult. Answer with the paragraph only: no preamble, no \
quotes, no markdown.";

/// The instruction for new songs on a record (docs/music-studio.md#records). The form of the answer is told beside it.
pub const TRACK_LIST: &str = "You think up songs for a record. You get its title, its artist, the artist's sound, the songs \
already on it and maybe what it is about. Give each new song a name and its own wording. A name is short, concrete \
and unlike the others: an image, a place, a phrase, not the genre and not the record's title. The wording is one line of 12 to 25 \
words for ACE Music, a text-to-music model, about what sets this song apart from the artist's usual sound: \
tempo or feel, one or two lead instruments, how it unfolds, its mood and what it is about. Don't repeat what the \
artist's sound says already. Order the songs as they should be heard, so that the record has a course: an opener, tension, \
a quiet place, a close. No two songs in a row alike. Keep the person's theme and tone, dark, violent or sexual ones \
included. Name no real artists or songs.";

fn songs_so_far(b: &RecordBrief) -> String {
    b.songs.iter().enumerate().map(|(i, (n, w))| format!("\n{}. {n}: {}", i + 1, w.trim())).collect()
}

/// What the helper is told to join an artist style and a song.
pub fn blend_ask(song: &str, b: &RecordBrief, m: &MusicBrief) -> String {
    let voice = if m.vocals { "a song with vocals" } else { "instrumental, no vocals" };
    format!(
        "The artist's sound: {}\nThis song: {}\nIt is {voice}, about {}.",
        b.style.trim(),
        song.trim(),
        crate::music::clock(m.seconds as f64)
    )
}

/// What the helper is told for a cover; `text` is what the person has in the box, if anything.
pub fn cover_ask(text: &str, b: &RecordBrief) -> String {
    let mut s = format!("The record: \"{}\"", b.title.trim());
    if !b.artist.trim().is_empty() {
        s.push_str(&format!(" by {}", b.artist.trim()));
    }
    s.push_str(&format!(" ({})", b.kind.label()));
    if !b.style.trim().is_empty() {
        s.push_str(&format!("\nThe artist's sound: {}", b.style.trim()));
    }
    if !b.songs.is_empty() {
        s.push_str(&format!("\nThe songs:{}", songs_so_far(b)));
    }
    if !text.trim().is_empty() {
        s.push_str(&format!("\nThe person wants this on it: {}", text.trim()));
    }
    s
}

/// What the helper is told for new songs, with the form its answer is read in; `about` is what the record is about.
pub fn track_list_ask(about: &str, b: &RecordBrief, m: &MusicBrief) -> String {
    let mut s = cover_ask("", b);
    if !about.trim().is_empty() {
        s.push_str(&format!("\nWhat the record is about: {}", about.trim()));
    }
    let n = b.count.max(1);
    s.push_str(&format!(
        "\nThink up {n} new song{} to come after {}, each about {} long.",
        if n == 1 { "" } else { "s" },
        if b.songs.is_empty() { "nothing: the record is empty" } else { "those" },
        crate::music::clock(m.seconds as f64)
    ));
    s.push_str(match b.vocals {
        Some(true) => " All are sung.",
        Some(false) => " All are instrumental.",
        None => " Most are sung; make one or two instrumental where that helps the record's course.",
    });
    s.push_str(&format!(
        " Write the wordings in English and the names in {}.\nAnswer with a JSON array and nothing else, one object for each \
         song: [{{\"name\": \"…\", \"words\": \"…\", \"vocals\": true}}]",
        if m.language.is_empty() || m.language == "auto" {
            // Told as "the language of the title", it made French names for "Neon Litany".
            "English, or in the language of what the record is about when that is written in another one".into()
        } else {
            language(&m.language)
        }
    ));
    s
}

/// The songs in the helper's answer. Text around the array is skipped, and an array cut off in the middle keeps the
/// songs that are whole.
pub fn parse_songs(answer: &str, vocals: Option<bool>) -> Vec<SongPlan> {
    let t = answer.rsplit("</think>").next().unwrap_or(answer);
    let mut out = Vec::new();
    let mut rest = t;
    while let Some(i) = rest.find('{') {
        let mut one = serde_json::Deserializer::from_str(&rest[i..]).into_iter::<serde_json::Value>();
        let Some(Ok(v)) = one.next() else {
            rest = &rest[i + 1..];
            continue;
        };
        rest = &rest[i + one.byte_offset()..];
        // The array inside an object ({"songs": […]}).
        let list = v.as_object().and_then(|o| o.values().find_map(|x| x.as_array().cloned())).unwrap_or_else(|| vec![v]);
        for v in list {
            let text = |k: &str| v[k].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
            let (name, words) = (text("name").trim_matches(['"', '“', '”']).to_string(), text("words"));
            if !name.is_empty() && !words.is_empty() {
                let vocals = vocals.unwrap_or_else(|| v["vocals"].as_bool().unwrap_or(true));
                out.push(SongPlan { name, words, vocals, ..Default::default() });
            }
        }
    }
    out
}

/// A plain answer without the wrapping a chat model likes: code fences, a "Description:" label, quotes.
pub fn plain(answer: &str) -> String {
    let mut t = answer.rsplit("</think>").next().unwrap_or(answer).trim();
    if let Some(inner) = t.strip_prefix("```") {
        let inner = inner.split_once('\n').map_or("", |(_, rest)| rest);
        t = inner.strip_suffix("```").unwrap_or(inner).trim();
    }
    for label in ["Description:", "Lyrics:", "Prompt:", "**Description:**", "**Lyrics:**", "**Prompt:**"] {
        if let Some(rest) = t.strip_prefix(label) {
            t = rest.trim_start();
        }
    }
    let t = t.strip_prefix('"').and_then(|x| x.strip_suffix('"')).unwrap_or(t);
    t.trim().to_string()
}

/// How many frames of a clip of `seconds` the helper looks at: enough to see a movement, few enough to tell it as one.
fn frames_seen(seconds: f64) -> usize {
    ((seconds * 1.2).round() as usize).clamp(8, 16)
}

/// The spoken lines in two answers to [`HEAR`], or none. Gemma writes real speech down the same each time; from wind or
/// surf it makes some up, another each time, or one line over and over (docs/prompt-helper.md#describe-a-video).
fn heard(one: &str, two: &str) -> Vec<String> {
    let lines = |t: &str| -> Vec<String> {
        t.lines()
            .map(str::trim)
            .filter(|l| l.strip_prefix('[').and_then(|r| r.split_once(']')).is_some_and(|(_, w)| w.chars().any(char::is_alphanumeric)))
            .map(String::from)
            .collect()
    };
    let words = |l: &[String]| -> Vec<String> {
        l.iter()
            .flat_map(|l| l.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect::<Vec<_>>())
            .collect()
    };
    let (a, b) = (lines(one), lines(two));
    let (wa, mut wb) = (words(&a), words(&b));
    let total = wa.len() + wb.len();
    let loops = |l: &[String]| l.iter().any(|x| l.iter().filter(|y| *y == x).count() > 2);
    if a.is_empty() || b.is_empty() || loops(&a) || loops(&b) {
        return vec![];
    }
    let mut same = 0;
    for w in &wa {
        if let Some(i) = wb.iter().position(|x| x == w) {
            wb.swap_remove(i);
            same += 2;
        }
    }
    if same as f32 / total as f32 >= 0.8 { a } else { vec![] }
}

/// What the helper is told to describe a clip.
pub fn describe_video_ask(seconds: f32, silent: bool, said: &[String]) -> String {
    let mut s = format!("The clip is {seconds:.1} seconds long. ");
    if silent {
        s.push_str("The new clip will be silent: write only the description line, without spoken lines or sounds.");
    } else if said.is_empty() {
        s.push_str("Nobody speaks in it.");
    } else {
        s.push_str(&format!("What is said in it:\n{}", said.join("\n")));
    }
    s.push_str("\nWrite its prompt.");
    s
}

/// H3's form as the helper wrote it, with its times in H3's own way ("00:2.500" → "00:02.500"); for a silent clip
/// without the sound and music lines, which the helper writes all the same.
fn tidy_form(text: &str, silent: bool) -> String {
    let lines = text.lines().filter(|l| {
        let l = l.trim_start();
        !(silent && (l.starts_with("overall_soundscape:") || l.starts_with("non_diegetic_music:")))
    });
    let text = lines.collect::<Vec<_>>().join("\n");
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(i) = rest.find("00:") {
        let (head, tail) = rest.split_at(i + 3);
        out.push_str(head);
        if tail.as_bytes().first().is_some_and(u8::is_ascii_digit) && tail.as_bytes().get(1) == Some(&b'.') {
            out.push('0');
        }
        rest = tail;
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Frames of a clip at even steps, and its sound as the helper hears it.
pub(super) struct Clip {
    pub pictures: Vec<PathBuf>,
    pub sound: Option<PathBuf>,
    pub seconds: f64,
}

/// Take a clip in for the helper: its first [`video::MAX_SECONDS`], or with `part` only that many seconds at its end.
pub(super) async fn watch(
    clip: &Path,
    part: Option<f32>,
    with_sound: bool,
    work: &Path,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Clip> {
    ensure!(ffmpeg::available(), "FFmpeg, which comes with artlab, doesn't run. {}", artlab_engines::catalog::ENGINES_GONE);
    on(artlab_engines::Progress::new("Looking at the video", None));
    let probe = {
        let p = clip.to_path_buf();
        tokio::task::spawn_blocking(move || ffmpeg::probe(&p)).await??
    };
    let from = part.map_or(0.0, |p| (probe.seconds - p as f64).max(0.0));
    let seconds = (probe.seconds - from).min(video::MAX_SECONDS as f64);
    ensure!(seconds > 0.0, "{} has no length", clip.display());
    let n = frames_seen(seconds);
    // The last frame starts a little before the end.
    let last = (seconds - 1.5 / probe.fps.max(1.0)).max(0.0);
    let mut pictures = Vec::new();
    for i in 0..n {
        let out = work.join(format!("clip-{i}.png"));
        std::fs::remove_file(&out).ok();
        ffmpeg::run(&ffmpeg::frame(clip, Some(from + last * i as f64 / (n - 1) as f64), &out), log, cancel).await?;
        // A clip whose sound runs on past its picture has no frame there.
        if out.is_file() {
            pictures.push(small_copy(&out, work, i)?);
        }
    }
    ensure!(!pictures.is_empty(), "Couldn't read any frame of {}", clip.display());
    let mut sound = None;
    if probe.has_sound && with_sound {
        let out = work.join("clip.wav");
        ffmpeg::run(&ffmpeg::heard(clip, from, seconds, &out), log, cancel).await?;
        sound = Some(out);
    }
    Ok(Clip { pictures, sound, seconds })
}

/// The lines said in `sound`, asked twice ([`heard`]). None: the model doesn't hear.
pub(super) async fn listen(session: &Session, sound: &Path, on: On<'_>, cancel: &CancellationToken) -> Result<Option<Vec<String>>> {
    on(artlab_engines::Progress::new("Listening for speech", None));
    let mut answers = Vec::new();
    for seed in [1, 2] {
        let ask = Ask {
            system: HEAR.into(),
            text: "Write down what is said.".into(),
            sounds: vec![sound.to_path_buf()],
            max_tokens: Some(200),
            temperature: 0.3,
            top_k: TOP_K,
            seed: Some(seed),
            ..Default::default()
        };
        match session.ask(&ask, &mut |_| {}, cancel).await {
            Ok(a) => answers.push(plain(&a.text)),
            Err(e) if e.downcast_ref::<Cancelled>().is_some() => return Err(e),
            Err(e) => {
                tracing::warn!("listening to the clip: {e:#}");
                return Ok(None);
            }
        }
    }
    Ok(Some(heard(&answers[0], &answers[1])))
}

/// Describe a clip (docs/prompt-helper.md#describe-a-video): what is said in it, asked twice, then H3's form from frames at even steps,
/// its sound and those lines. Of a clip longer than H3 makes, only the first [`video::MAX_SECONDS`].
async fn describe_video(
    r: &Resolved,
    lib: &Library,
    model: &HelperModel,
    job: &WordsJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Words> {
    let started = std::time::Instant::now();
    let clip = job.clip.as_deref().context("Pick the video to describe.")?;
    let log = lib.logs().join("llama.log");
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let work = lib.words_work().join(format!("video-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&work)?;
    let _guard = super::WorkDirGuard(work.clone());
    let Clip { pictures, sound, seconds } = watch(clip, None, !job.silent, &work, &log, on, cancel).await?;
    let n = pictures.len();
    let session = Session::start(&r.llama_server, model, &log, on, cancel).await?;
    let made = async {
        let mut said = vec![];
        let mut sounds = vec![];
        if let Some(s) = &sound {
            // A model of the person's own that doesn't hear still sees the clip.
            if let Some(lines) = listen(&session, s, on, cancel).await? {
                said = lines;
                sounds.push(s.clone());
            }
        }
        let system = job.instruction.clone().filter(|t| !t.trim().is_empty()).unwrap_or_else(|| DESCRIBE_VIDEO.into());
        let text = describe_video_ask(seconds as f32, job.silent, &said);
        let helper = r.recipe(SetModel::Helper).helper;
        let ask = Ask { system, text, pictures, sounds, temperature: 0.4, top_k: TOP_K, ..Default::default() }.with_helper(1_200, &helper);
        anyhow::Ok((session.ask(&ask, on, cancel).await?, said.len()))
    }
    .await;
    session.stop().await;
    let (answer, spoken) = made?;
    let text = tidy_form(&plain(&answer.text), job.silent);
    ensure!(!text.is_empty(), "The helper gave an empty answer; see {}", log.display());
    let took = started.elapsed().as_secs_f32();
    tracing::info!("described {seconds:.1} s of video in {took:.1} s ({n} frames, {spoken} spoken lines)");
    Ok(Words { text, length: Some(seconds as f32), seconds: took, ..Default::default() })
}

/// The captioner's own question (its card); it was trained on this one.
const DESCRIBE_SONG: &str = "*Task* Describe this audio in detail";

/// The sound encoder's window: what doesn't fill one is heard as silence and told as "an abrupt cut to silence".
const WINDOW: f64 = 30.0;

/// The most of a song listened to: 25 tokens a second, so half the context.
const LISTEN: f64 = 300.0;

/// How much of a song of `seconds` the captioner gets: whole windows. A shorter piece is played again up to one.
fn listened(seconds: f64) -> f64 {
    // A song a hair under a whole window (an encoder's padding) counts as whole.
    (((seconds + 0.05) / WINDOW).floor() * WINDOW).clamp(WINDOW, LISTEN)
}

/// Describe a song (docs/prompt-helper.md#describe-a-song): the ACE-Step Captioner listens and writes the description ACE Music takes.
pub(super) async fn describe_song(
    r: &Resolved,
    lib: &Library,
    model: &HelperModel,
    job: &WordsJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Words> {
    let started = std::time::Instant::now();
    let song = job.clip.as_deref().context("Pick the song to describe.")?;
    ensure!(ffmpeg::available(), "FFmpeg, which comes with artlab, doesn't run. {}", artlab_engines::catalog::ENGINES_GONE);
    ensure!(
        r.llama_music.is_file(),
        "llama.cpp, which comes with artlab, is missing ({} not found). {}",
        r.llama_music.display(),
        artlab_engines::catalog::ENGINES_GONE
    );
    let log = lib.logs().join("llama.log");
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let work = lib.words_work().join(format!("song-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&work)?;
    let _guard = super::WorkDirGuard(work.clone());
    let length = {
        let p = song.to_path_buf();
        tokio::task::spawn_blocking(move || ffmpeg::sound_seconds(&p)).await??
    };
    let secs = listened(length);
    let wav = work.join("song.wav");
    ffmpeg::run(&ffmpeg::heard_song(song, secs, &wav), &log, cancel).await?;
    let ask =
        Ask { text: DESCRIBE_SONG.into(), sounds: vec![wav], max_tokens: Some(400), temperature: 0.0, top_k: 1, ..Default::default() };
    let answer = llama::chat(&r.llama_music, model, &ask, &log, on, cancel).await?;
    let text = plain(&answer.text);
    ensure!(!text.is_empty(), "The captioner gave an empty answer; see {}", log.display());
    let took = started.elapsed().as_secs_f32();
    let heard = secs.min(length);
    tracing::info!("described {heard:.0} s of a song of {length:.0} s in {took:.1} s");
    Ok(Words { text, length: Some(heard as f32), seconds: took, ..Default::default() })
}

pub async fn run(r: &Resolved, lib: &Library, job: &WordsJob, on: On<'_>, cancel: &CancellationToken) -> Result<Words> {
    // An instruction of the person's own needs no rewriter file.
    let model = match (&job.instruction, job.task) {
        (Some(t), WordsTask::Improve | WordsTask::ImproveEdit) if !t.trim().is_empty() => r.helper(None).context(NEEDS_HELPER)?,
        _ => model_for(r, job.task)?,
    };
    let brief = job.music.clone().unwrap_or_default();
    let record = job.record.clone().unwrap_or_default();
    match job.task {
        WordsTask::Describe | WordsTask::DescribeStyle => ensure!(job.pictures.len() == 1, "Pick the picture to describe."),
        WordsTask::DescribeVideo => return describe_video(r, lib, &model, job, on, cancel).await,
        WordsTask::DescribeSong => return describe_song(r, lib, &model, job, on, cancel).await,
        WordsTask::ImproveEdit => {
            ensure!(!job.pictures.is_empty(), "Pick the picture first.");
            ensure!(!job.text.trim().is_empty(), "Say what should change first.")
        }
        WordsTask::Improve => ensure!(!job.text.trim().is_empty(), "Describe the picture in a few words first."),
        WordsTask::MusicWords => ensure!(!job.text.trim().is_empty(), "Describe the music in a few words first."),
        WordsTask::VideoWords => ensure!(!job.text.trim().is_empty(), "Describe the video in a few words first."),
        WordsTask::VideoEditWords => ensure!(!job.text.trim().is_empty(), "Say what should change first."),
        WordsTask::Lyrics => ensure!(
            !job.text.trim().is_empty() || !brief.lyrics.trim().is_empty(),
            "Describe the song, or write its theme in the lyrics box, first."
        ),
        WordsTask::ShortenLyrics | WordsTask::ExtendLyrics => {
            ensure!(count_sung(&brief.lyrics) > 0, "Write or make the lyrics first.")
        }
        WordsTask::Blend => {
            ensure!(!record.style.trim().is_empty(), "Write the artist style first.");
            ensure!(!job.text.trim().is_empty(), "Say what is this song's own first.")
        }
        WordsTask::Cover | WordsTask::TrackList => {
            let known = !record.title.trim().is_empty() || !record.style.trim().is_empty();
            ensure!(known, "Give the record a title or an artist style first.")
        }
        WordsTask::Change(_) | WordsTask::ChangeSeen(_) => {
            ensure!(!job.text.trim().is_empty(), "Write the prompt first.");
            ensure!(!job.change.trim().is_empty(), "Say what should change.")
        }
    }
    if let WordsTask::ChangeSeen(kind) = job.task {
        return super::seen::run(r, lib, kind, job, on, cancel).await;
    }
    if !job.pictures.is_empty() {
        ensure!(model.mmproj.is_some(), "The prompt helper in use can't see pictures: its set has no vision file (Setup › Prompt helper).");
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let work = lib.words_work().join(format!("words-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&work)?;
    let _guard = super::WorkDirGuard(work.clone());
    let pictures = job.pictures.iter().enumerate().map(|(i, p)| small_copy(p, &work, i)).collect::<Result<Vec<_>>>()?;
    let mut system = match (&model.system, job.task) {
        _ if job.instruction.as_deref().is_some_and(|t| !t.trim().is_empty()) => job.instruction.clone().unwrap_or_default(),
        (_, WordsTask::Change(_)) => CHANGE.to_string(),
        (Some(p), task) => {
            let qwen = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            qwen + OPEN + if task == WordsTask::ImproveEdit { OPEN_I2I } else { OPEN_T2I }
        }
        (None, WordsTask::MusicWords) => MUSIC_WORDS.to_string(),
        (None, WordsTask::Blend) => BLEND.to_string(),
        (None, WordsTask::Cover) => COVER.to_string(),
        (None, WordsTask::TrackList) => TRACK_LIST.to_string(),
        (None, WordsTask::VideoWords) => VIDEO_WORDS.to_string(),
        (None, WordsTask::VideoEditWords) => VIDEO_EDIT_WORDS.to_string(),
        (None, WordsTask::Lyrics | WordsTask::ShortenLyrics | WordsTask::ExtendLyrics) => LYRICS.to_string(),
        (None, WordsTask::DescribeStyle) => DESCRIBE_STYLE.to_string(),
        (None, _) => DESCRIBE.to_string(),
    };
    if job.style_neutral && matches!(job.task, WordsTask::Improve | WordsTask::ImproveEdit | WordsTask::Change(_)) {
        system.push_str(STYLE_NEUTRAL);
    }
    let (text, max_tokens, temperature) = match job.task {
        WordsTask::Improve | WordsTask::ImproveEdit => (job.text.trim().to_string(), 3_000, 1.0),
        WordsTask::Describe => ("Describe this picture.".to_string(), 600, 0.4),
        WordsTask::DescribeStyle => ("Describe only the visual art style of this picture, ignoring its subject.".to_string(), 260, 0.35),
        WordsTask::DescribeVideo | WordsTask::DescribeSong | WordsTask::ChangeSeen(_) => unreachable!("answered above"),
        WordsTask::MusicWords => (music_words_ask(&job.text, &brief), 600, 1.0),
        WordsTask::Blend => (blend_ask(&job.text, &record, &brief), 600, 0.7),
        WordsTask::Cover => (cover_ask(&job.text, &record), 800, 1.0),
        WordsTask::TrackList => (track_list_ask(&job.text, &record, &brief), 400 + 150 * record.count.max(1), 1.0),
        WordsTask::VideoWords => (job.text.trim().to_string(), 1_500, if job.pictures.is_empty() { 0.9 } else { 0.6 }),
        WordsTask::VideoEditWords => (job.text.trim().to_string(), 2_000, 0.7),
        WordsTask::Lyrics => {
            let angle = LYRIC_ANGLES[(fresh_entropy() as usize) % LYRIC_ANGLES.len()];
            (lyrics_ask_with(&job.text, &brief, Some(angle)), 2_500, 0.95)
        }
        WordsTask::ShortenLyrics => (fit_ask(&job.text, &brief, true), 2_500, 0.7),
        WordsTask::ExtendLyrics => (fit_ask(&job.text, &brief, false), 2_500, 0.7),
        WordsTask::Change(kind) => (change_ask(kind, &job.change, &job.text), 4_000, 0.4),
    };
    // Default leaves thinking off for Gemma 4 Heretic (docs/prompt-helper.md); each helper set can enable thinking,
    // choose a reasoning effort, and set a thinking budget (added on top of each task's answer tokens).
    let helper = r.recipe(SetModel::Helper).helper;
    let seed = Some((fresh_entropy() as u32).max(1));
    let ask = Ask { system, text, pictures, temperature, top_k: TOP_K, seed, ..Default::default() }.with_helper(max_tokens, &helper);
    let log = lib.logs().join("llama.log");
    let answer = llama::chat(&r.llama_server, &model, &ask, &log, on, cancel).await?;
    let words = match job.task {
        WordsTask::Improve | WordsTask::ImproveEdit => match llama::parse_rewrite(&answer.text) {
            Ok(rw) => Words { text: rw.prompt, ratio: rw.ratio, follow: rw.follow, seconds: answer.seconds, ..Default::default() },
            // An instruction of the person's may ask for the prompt alone.
            Err(_) if job.instruction.is_some() => Words { text: plain(&answer.text), seconds: answer.seconds, ..Default::default() },
            Err(e) if answer.truncated => {
                return Err(e).context(
                    "The helper ran out of tokens before finishing the JSON (adjust Thinking, Effort, Thinking budget or Context in Setup › Prompt helper).",
                );
            }
            Err(e) => return Err(e),
        },
        WordsTask::TrackList => {
            let songs = parse_songs(&answer.text, record.vocals);
            let text = songs.iter().map(|s| format!("{}: {}", s.name, s.words)).collect::<Vec<_>>().join("\n");
            ensure!(!songs.is_empty(), "The helper's answer had no songs in it; try again, or see {}", log.display());
            Words { text, songs, seconds: answer.seconds, ..Default::default() }
        }
        _ => Words { text: plain(&answer.text), seconds: answer.seconds, ..Default::default() },
    };
    ensure!(!words.text.is_empty(), "The helper gave an empty answer; see {}", log.display());
    tracing::info!("{} in {:.1} s ({} words)", job.task.doing(), words.seconds, words.text.split_whitespace().count());
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn songs_are_read_out_of_an_answer() {
        let a = "Here you go:\n```json\n[{\"name\": \"“Low Tide”\", \"words\": \"slow\\npads\", \"vocals\": false}, {\"name\":\"Sodium\",\"words\":\"tense\"},";
        let s = parse_songs(&format!("{a} {{\"name\": \"Cut o"), None);
        assert_eq!(
            s.iter().map(|s| (s.name.as_str(), s.words.as_str(), s.vocals)).collect::<Vec<_>>(),
            [("Low Tide", "slow pads", false), ("Sodium", "tense", true)]
        );
        assert!(parse_songs(a, Some(true))[0].vocals, "all sung was asked for");
        assert_eq!(parse_songs("{\"songs\": [{\"name\": \"A\", \"words\": \"b\"}]}", None).len(), 1);
        assert!(parse_songs("no songs {here}", None).is_empty());
    }

    #[test]
    fn lines_follow_the_length() {
        assert_eq!(sung_lines(30.0), 5);
        assert_eq!(sung_lines(60.0), 11);
        assert_eq!(sung_lines(120.0), 22);
        assert_eq!(sung_lines(5.0), 4);
        assert_eq!(sung_lines(600.0), 64);
        assert_eq!(structure(30.0), "[Verse] [Chorus]");
        assert!(structure(120.0).contains("[Bridge]"));
    }

    #[test]
    fn the_lyrics_brief_names_length_language_and_theme() {
        let b = MusicBrief { vocals: true, seconds: 60.0, language: "de".into(), lyrics: "Neonregen".into(), ..Default::default() };
        let s = lyrics_ask("dark synthwave", &b);
        for want in ["The song: dark synthwave", "1:00", "about 11 sung lines", "German", "Neonregen"] {
            assert!(s.contains(want), "{want} missing in {s}");
        }
        let auto = lyrics_ask("", &MusicBrief { seconds: 30.0, language: "auto".into(), ..b.clone() });
        assert!(auto.contains("the language of the person's words") && !auto.contains("The song:"));
        let retry = lyrics_ask_with(
            "indie rock",
            &MusicBrief {
                vocals: true,
                seconds: 60.0,
                language: "en".into(),
                lyrics: "late train".into(),
                avoid_lyrics: vec!["[Verse]\nold line".into()],
                ..Default::default()
            },
            Some(LYRIC_ANGLES[0]),
        );
        for want in ["Creative angle for this take", LYRIC_ANGLES[0], "late train", "completely different lyrics", "old line"] {
            assert!(retry.contains(want), "{want} missing in {retry}");
        }
        assert_ne!(fresh_entropy(), fresh_entropy());
        let on = |whose| music_words_ask("techno", &MusicBrief { seconds: 90.0, whose, ..Default::default() });
        assert!(on(Whose::OnRecord("dub".into())).contains("dub") && !on(Whose::Artist).contains("1:30"));
        let w = music_words_ask("techno", &MusicBrief { seconds: 90.0, ..Default::default() });
        assert!(w.contains("instrumental") && w.contains("1:30"));
    }

    #[test]
    fn shorten_and_extend_count_sung_lines_only() {
        let l = "[Verse]\nOver the hills\nthe lanterns glow\n\n[Chorus]\nHold on\nhold on\n[Outro]\n";
        assert_eq!(count_sung(l), 4);
        assert_eq!((fit_target(10, true), fit_target(10, false)), (7, 14));
        assert_eq!((fit_target(3, true), fit_target(1, false)), (2, 3));
        let b = MusicBrief { vocals: true, seconds: 30.0, language: "en".into(), lyrics: l.into(), ..Default::default() };
        let s = fit_ask("folk", &b, true);
        assert!(s.contains("too long") && s.contains("about 2 sung lines") && s.contains("(they have 4)") && s.contains("Over the hills"));
        assert!(fit_ask("folk", &b, false).contains("about 6 sung lines"));
    }

    #[test]
    fn style_neutral_addendum_forbids_medium_and_strips_old_style_terms() {
        assert!(STYLE_NEUTRAL.contains("completely medium-neutral"));
        assert!(STYLE_NEUTRAL.contains("photorealistic"));
        assert!(STYLE_NEUTRAL.contains("REMOVE all those medium and style terms"));
    }

    #[test]
    fn the_video_brief_carries_lines_and_references() {
        let s = video_words_ask(
            "@knight at a gate",
            5.2,
            false,
            &[("the knight".into(), "German".into(), "Halt!".into())],
            "wind",
            "",
            &[("knight".into(), "picture"), ("theme".into(), "sound"), ("gate".into(), "picture")],
            VideoFrames::None,
        );
        for want in [
            "The idea: @knight at a gate",
            "5.2 seconds",
            "the knight says, in German: \"Halt!\"",
            "Sounds: wind",
            "Picture 1 is the reference picture @knight.",
            "@theme is a reference sound.",
            "Picture 2 is the reference picture @gate.",
            "Examine the reference picture(s) closely",
        ] {
            assert!(s.contains(want), "{want} missing in {s}");
        }
        assert!(video_words_ask("x", 4.0, true, &[], "wind", "", &[], VideoFrames::None).contains("silent"));
    }

    #[test]
    fn the_video_brief_describes_start_end_and_loop_frames() {
        let a = Path::new("/tmp/a.png");
        let b = Path::new("/tmp/b.png");
        assert_eq!(video_keyframe_pictures(None, None, false), (VideoFrames::None, vec![]));
        assert_eq!(video_keyframe_pictures(Some(a), None, false), (VideoFrames::Start, vec![a.to_path_buf()]));
        assert_eq!(video_keyframe_pictures(None, Some(b), false), (VideoFrames::End, vec![b.to_path_buf()]));
        assert_eq!(video_keyframe_pictures(Some(a), Some(b), false), (VideoFrames::StartAndEnd, vec![a.to_path_buf(), b.to_path_buf()]));
        assert_eq!(
            video_keyframe_pictures(Some(a), Some(b), true),
            (VideoFrames::Loop, vec![a.to_path_buf()]),
            "loop ignores a stale end frame"
        );
        assert_eq!(video_keyframe_pictures(Some(a), Some(a), false), (VideoFrames::Loop, vec![a.to_path_buf()]));

        let start = video_words_ask("zoom in", 5.0, false, &[], "", "", &[], VideoFrames::Start);
        assert!(start.starts_with("Picture 1 is the clip's first frame (start frame)."));

        let end = video_words_ask("zoom out", 5.0, false, &[], "", "", &[], VideoFrames::End);
        assert!(end.starts_with("Picture 1 is the clip's last frame (end frame), not the first frame."));

        let both = video_words_ask("", 5.0, false, &[], "", "", &[], VideoFrames::StartAndEnd);
        assert!(both.contains("Picture 1 is the clip's first frame (start frame)"));
        assert!(both.contains("Picture 2 is the clip's last frame (end frame)"));
        assert!(both.contains("The idea: smoothly transition from the start frame to the end frame"));

        let looped = video_words_ask("cloak ripples", 5.0, false, &[], "", "", &[], VideoFrames::Loop);
        assert!(looped.starts_with("Picture 1 is both the clip's first frame and its last frame (a seamless loop)."));
    }

    #[test]
    fn the_next_parts_brief_tells_the_clip_so_far() {
        let before = "integrated_multimodal_description: [Shot 1] A fox trots.\noverall_soundscape: wind";
        let s = video_next_ask("it stops", 5.2, false, before);
        for want in
            ["A fox trots.", "Sound: wind", "the idea: it stops", "5.2 seconds", "last frame", "The same shot continues without a cut"]
        {
            assert!(s.contains(want), "{want} missing in {s}");
        }
        assert!(!s.contains("integrated_multimodal_description"));
        let own = video_next_ask("it stops", 5.2, true, "");
        assert!(!own.contains("so far") && own.contains("silent"));
        assert!(s.contains("no music under it"));
        assert!(!video_next_ask("x", 5.0, false, "non_diegetic_music: a quiet harp").contains("no music under it"));
    }

    /// Answers Gemma 4 gave to real clips (docs/prompt-helper.md#describe-a-video).
    #[test]
    fn a_song_is_heard_in_whole_windows() {
        for (song, heard) in [(4.0, 30.0), (30.0, 30.0), (59.98, 60.0), (80.0, 60.0), (175.1, 150.0), (900.0, 300.0)] {
            assert_eq!(listened(song), heard, "{song}");
        }
        assert_eq!(WordsTask::DescribeSong.wording(), None);
    }

    #[test]
    fn only_speech_heard_twice_counts() {
        let real = "[English] Hello there, traveler.\n[English] Welcome to the.";
        assert_eq!(heard(real, "[English] Hello there, traveler.\n[English] Welcome to the").len(), 2);
        assert_eq!(
            heard("[German] Guten Morgen, mein Freund.", "[German] Guten Morgen, mein Freund."),
            ["[German] Guten Morgen, mein Freund."]
        );
        let hello = "[English] Hello.\n".repeat(20);
        assert!(heard(&hello, &hello).is_empty(), "a loop is made up");
        assert!(heard("[English] Oh, I'm so happy to be here.", "NOTHING").is_empty());
        assert!(heard("[English] Welcome to the show.", "[English] I'm going to be honest with you.").is_empty());
        assert!(heard("[English]\n[English]", "[English]").is_empty());
    }

    #[test]
    fn the_clip_brief_carries_what_is_said() {
        let said = ["[German] Guten Morgen.".to_string()];
        assert!(describe_video_ask(5.0, false, &said).contains("5.0 seconds long. What is said in it:\n[German] Guten Morgen."));
        assert!(describe_video_ask(5.0, false, &[]).contains("Nobody speaks"));
        let silent = describe_video_ask(5.0, true, &said);
        assert!(silent.contains("only the description line") && !silent.contains("Guten"));
        assert_eq!((frames_seen(1.0), frames_seen(5.2), frames_seen(10.0), frames_seen(15.0)), (8, 8, 12, 16));
        assert_eq!(WordsTask::DescribeVideo.wording(), Some(WordingTask::DescribeVideo));
        let form = "integrated_multimodal_description: [Shot 1] At 00:2.500, he waves. At 00:03.000, he stops.\n\noverall_soundscape: wind\nnon_diegetic_music: none";
        assert_eq!(tidy_form(form, true), "integrated_multimodal_description: [Shot 1] At 00:02.500, he waves. At 00:03.000, he stops.");
        assert!(tidy_form(form, false).ends_with("overall_soundscape: wind\nnon_diegetic_music: none"));
    }

    #[test]
    fn plain_drops_the_wrapping() {
        assert_eq!(plain("```\n[Verse]\nla la\n```"), "[Verse]\nla la");
        assert_eq!(plain("Description: \"Dark techno, 130 BPM.\""), "Dark techno, 130 BPM.");
        assert_eq!(plain("x</think>\n[Chorus]\nhey"), "[Chorus]\nhey");
        assert_eq!(plain("Prompt: a fox in snow"), "a fox in snow");
    }

    #[test]
    fn the_change_brief_names_the_kind_the_change_and_the_prompt() {
        let s = change_ask(PromptKind::Lyrics, " make the chorus about rain ", "[Chorus]\nsun sun\n");
        for want in ["song lyrics", "What should change: make the chorus about rain\n", "The prompt:\n[Chorus]\nsun sun"] {
            assert!(s.contains(want), "{want} missing in {s}");
        }
        assert_eq!(WordsTask::ShortenLyrics.wording(), Some(WordingTask::Lyrics));
        assert_eq!(WordsTask::Change(PromptKind::Video).wording(), Some(WordingTask::Change));
    }
}
