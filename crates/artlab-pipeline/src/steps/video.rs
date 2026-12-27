//! The Video studio (docs/video-studio.md): video with sound from MiniMax H3 through stable-diffusion.cpp. Generate
//! (words, a start and/or end picture), References (Ref2VA), Extend (continue a clip), Upscale (a second pass at a
//! larger size), Edit (`video_edit`) and Finish (trim, loop, fades, soundtrack, loudness). Every result is a Video version
//! (`video-N.mp4`, with `video-N-poster.jpg` beside it) of a video asset, with a record, and "AI-generated with
//! MiniMax H3" in the file's metadata (the licence's §III.3 and AUP 12).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::settings::{Recipe, SetModel};
use artlab_core::{Asset, Library, Settings, StepState};
use artlab_engines::catalog::Resolved;
use artlab_engines::video::ffmpeg::{self, FinishSpec};
use artlab_engines::video::{self, DglValue, H3Files, Hires, Steer, VideoRequest};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use super::On;
use super::video_edit::EditForm;

/// What a try does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoTool {
    /// Words, with a start and/or end picture or neither (FL2VA).
    #[default]
    Generate,
    /// Pictures, clips and sounds named in the words (Ref2VA).
    References,
    /// Continue a version of this asset.
    Extend,
    /// A version of this asset with something changed, the rest as it is (Ref2VA; `video_edit`).
    Edit,
    /// A version again at a larger size: the latent upscaler and a few steps (to 768p), or Open-H3-Regenerate-2K's
    /// pass (768p to 1080p or 1440p). Older records call it "sharpen".
    #[serde(alias = "sharpen")]
    Upscale,
}

impl VideoTool {
    pub fn label(self) -> &'static str {
        match self {
            Self::Generate => "Generate",
            Self::References => "References",
            Self::Extend => "Extend",
            Self::Edit => "Edit",
            Self::Upscale => "Upscale",
        }
    }
}

/// What keeps H3 in the shot it goes on from; without it the model cuts to a new one (docs/video-studio.md#extend).
pub const SAME_SHOT: &str = "The same shot continues without a cut, the same camera, light and place.";

/// One line someone says (`<d>[German] …</d>`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Line {
    /// Who says it, in the scene's words ("the old man"); empty: whoever is speaking.
    pub who: String,
    /// The language in English ("German", "English", …).
    pub language: String,
    pub words: String,
}

/// The languages H3 speaks reliably (its card), in English as its prompt form names them.
pub const SPOKEN: &[&str] =
    &["English", "German", "French", "Spanish", "Italian", "Portuguese", "Russian", "Japanese", "Korean", "Chinese", "Arabic"];

/// One try.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoJob {
    pub tool: VideoTool,
    /// What happens (or H3's whole form, `integrated_multimodal_description: …`, as the helper writes it).
    pub words: String,
    /// The words as the person typed them, before `@name` became H3's tags (References); names the new video.
    pub typed: String,
    /// Ambience and effects (`overall_soundscape`).
    pub sound: String,
    /// Music under it (`non_diegetic_music`).
    pub music: String,
    pub lines: Vec<Line>,
    pub silent: bool,
    pub seconds: f32,
    /// "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"; for a start picture, "picture" keeps its shape.
    pub shape: String,
    /// The short side: 480 (draft) or 768 (H3's own). Edit: at most this, else the clip's own.
    pub short: u32,
    /// The 8-step Turbo LoRA (needs `minimax-h3-turbo`).
    pub fast: bool,
    /// Steps without Fast (None: the set's Standard steps, [`video::FULL_STEPS`] in Default).
    pub steps: Option<u32>,
    /// The MiniMax H3 set to draw with (docs/setup-and-models.md#model-sets); None: the one in use.
    pub set: Option<String>,
    /// None: a random one.
    pub seed: Option<u64>,
    pub start: Option<PathBuf>,
    pub end: Option<PathBuf>,
    pub pictures: Vec<PathBuf>,
    pub videos: Vec<PathBuf>,
    pub sounds: Vec<PathBuf>,
    /// The person's own LoRAs, with strengths.
    pub loras: Vec<(PathBuf, f32)>,
    /// Generate/References: a second pass up to the larger size in the same run (needs `minimax-h3-upscaler`).
    /// Older records call it "sharper".
    #[serde(alias = "sharper")]
    pub upscale: bool,
    /// Edit: make the sound anew (from `sound`, `music` and the words) instead of keeping the clip's.
    pub new_sound: bool,
    /// Extend/Edit/Upscale: the version of the asset to start from (its index).
    pub from: Option<usize>,
    /// Upscale through the latent upscaler: the size to reach, as a factor of the clip's (1.2–2).
    pub scale: f32,
    /// Upscale a 768p clip to this short side (1080 or 1440) with Open-H3-Regenerate-2K instead (needs
    /// `minimax-h3-regen2k`).
    pub to: Option<u32>,
    /// With `to`: the model card's 3 steps from σ 0.909 (details drawn anew) instead of 2 from σ 0.7 (keeps the take).
    pub redraw: bool,
    /// Upscale the quick way instead: RelayVSR ×2 (needs `relayvsr`), to `to` for a 768p clip, else twice the size.
    pub quick: bool,
}

impl Default for VideoJob {
    fn default() -> Self {
        Self {
            tool: VideoTool::Generate,
            words: String::new(),
            typed: String::new(),
            sound: String::new(),
            music: String::new(),
            lines: Vec::new(),
            silent: false,
            seconds: 5.0,
            shape: "16:9".into(),
            short: 480,
            fast: true,
            steps: None,
            set: None,
            seed: None,
            start: None,
            end: None,
            pictures: Vec::new(),
            videos: Vec::new(),
            sounds: Vec::new(),
            loras: Vec::new(),
            upscale: false,
            new_sound: false,
            from: None,
            scale: 1.6,
            to: None,
            redraw: false,
            quick: false,
        }
    }
}

impl VideoJob {
    /// The words a new video is named by: as typed (before `@name` became tags); of words in H3's form only the
    /// description, without its `[Shot n]` marks.
    pub fn typed_words(&self) -> String {
        let w = if self.typed.trim().is_empty() { self.words.trim() } else { self.typed.trim() };
        if let Some(f) = EditForm::parse(w) {
            return f.told();
        }
        let Some(form) = w.strip_prefix("integrated_multimodal_description:") else { return w.to_string() };
        let desc = form.lines().next().unwrap_or("");
        let mut out = String::new();
        let mut rest = desc;
        while let Some(i) = rest.find("[Shot") {
            out.push_str(&rest[..i]);
            rest = rest[i..].find(']').map_or("", |j| &rest[i + j + 1..]);
        }
        out.push_str(rest);
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// The words in H3's form: description (with the spoken lines in it), soundscape, music. Words already in the form
    /// (the helper's) go through as they are.
    pub fn prompt(&self) -> String {
        let words = self.words.trim();
        if words.starts_with("integrated_multimodal_description:") || EditForm::parse(words).is_some() {
            return words.to_string();
        }
        let mut desc = words.to_string();
        for l in self.lines.iter().filter(|l| !l.words.trim().is_empty()) {
            let who = if l.who.trim().is_empty() { "Someone".to_string() } else { capitalised(l.who.trim()) };
            let lang = if l.language.trim().is_empty() { "English" } else { l.language.trim() };
            if !desc.is_empty() && !desc.ends_with(['.', '!', '?']) {
                desc.push('.');
            }
            desc.push_str(&format!(" {who} says: <d>[{lang}] {}</d>", l.words.trim()));
        }
        let mut out = format!("integrated_multimodal_description: {}", desc.trim());
        if !self.silent {
            if !self.sound.trim().is_empty() {
                out.push_str(&format!("\noverall_soundscape: {}", self.sound.trim()));
            }
            if !self.music.trim().is_empty() {
                out.push_str(&format!("\nnon_diegetic_music: {}", self.music.trim()));
            }
        }
        out
    }

    /// A prompt in H3's form as a person reads it: the description, then "Sound: …" and "Music: …" lines; spoken
    /// lines as “words” (Language). Anything else as it is.
    pub fn readable_prompt(prompt: &str) -> String {
        let prompt = &super::video_edit::plain(prompt);
        let mut out = Vec::new();
        for line in prompt.lines() {
            let l = line.trim();
            let (label, rest) = if let Some(r) = l.strip_prefix("integrated_multimodal_description:") {
                ("", r)
            } else if let Some(r) = l.strip_prefix("overall_soundscape:") {
                ("Sound: ", r)
            } else if let Some(r) = l.strip_prefix("non_diegetic_music:") {
                ("Music: ", r)
            } else {
                ("", l)
            };
            let mut text = String::new();
            let mut rest = rest.trim();
            while let Some(i) = rest.find("<d>") {
                text.push_str(&rest[..i]);
                let after = &rest[i + 3..];
                let (said, tail) = after.split_once("</d>").unwrap_or((after, ""));
                let said = said.trim();
                match said.strip_prefix('[').and_then(|s| s.split_once(']')) {
                    Some((lang, w)) => text.push_str(&format!("“{}” ({lang})", w.trim())),
                    None => text.push_str(&format!("“{said}”")),
                }
                rest = tail;
            }
            text.push_str(rest);
            if !text.trim().is_empty() {
                out.push(format!("{label}{}", text.trim()));
            }
        }
        out.join("\n")
    }

    /// Extend's words: H3 learned films with cuts, so words that tell only what happens next make it cut to a new shot
    /// right after the carried frames (docs/video-studio.md#extend). These say it is the same shot going on, what the clip showed
    /// (`before`: the prompt the source was made with), then the new words; the sound and the music go on unless new
    /// ones are given. Words the helper already wrote in H3's form are used as they are.
    pub fn continuing(&self, before: &str) -> String {
        if let Some(form) = self.words.trim().strip_prefix("integrated_multimodal_description:") {
            let form = form.trim_start();
            if form.to_lowercase().contains("same shot continues") {
                return self.prompt();
            }
            let rest = form.strip_prefix("[Shot 1]").unwrap_or(form).trim_start();
            return format!("integrated_multimodal_description: [Shot 1] {SAME_SHOT} {rest}");
        }
        let before = &super::video_edit::plain(before);
        let part = |key: &str| before.lines().find_map(|l| l.trim().strip_prefix(key)).map(|v| v.trim().to_string()).unwrap_or_default();
        let mut was = part("integrated_multimodal_description:");
        if was.is_empty() && !before.contains(':') {
            was = before.trim().to_string();
        }
        // An extension's own words: what it added is what the clip ends on.
        if let Some((_, then)) = was.rsplit_once(" Then: ") {
            was = then.to_string();
        }
        let was = was.trim_start_matches("[Shot 1]").trim().trim_end_matches('.').to_string();
        let mut job = self.clone();
        let now = self.words.trim().trim_end_matches('.');
        job.words = if was.is_empty() {
            format!("[Shot 1] The same shot continues without a cut. Then: {now}.")
        } else {
            format!("[Shot 1] {SAME_SHOT} So far: {was}. Then: {now}.")
        };
        if job.sound.trim().is_empty() {
            let sound = part("overall_soundscape:");
            job.sound = if sound.is_empty() { String::new() } else { format!("{}, continuing seamlessly", sound.trim_end_matches('.')) };
        }
        if job.music.trim().is_empty() {
            let music = part("non_diegetic_music:");
            job.music = if music.is_empty() { String::new() } else { format!("{}, continuing seamlessly", music.trim_end_matches('.')) };
        }
        job.prompt()
    }

    /// The steps with Default's recipe.
    pub fn steps(&self) -> u32 {
        self.steps_in(&SetModel::H3.base_recipe())
    }

    /// The steps with a set's recipe: its Fast steps (its sigmas' when it has them), else this job's or the set's own.
    pub fn steps_in(&self, recipe: &Recipe) -> u32 {
        if self.fast {
            recipe.fast.draw.run_steps().unwrap_or(video::FAST_STEPS)
        } else {
            self.steps
                .or(recipe.standard.sigmas.as_ref().map(|s| s.len().saturating_sub(1) as u32))
                .or(recipe.standard.steps)
                .unwrap_or(video::FULL_STEPS)
        }
    }

    /// Width and height: the start (or end) picture's shape when "picture", else the chosen shape.
    pub fn size(&self) -> (u32, u32) {
        if self.shape == "picture"
            && let Some((w, h)) = self.start.as_ref().or(self.end.as_ref()).and_then(|p| artlab_geo::picture::dimensions(p).ok())
        {
            return video::size_for(&format!("{w}:{h}"), self.short);
        }
        video::size_for(&self.shape, self.short)
    }

    fn steer(&self) -> Steer {
        match self.tool {
            VideoTool::References => {
                Steer::References { pictures: self.pictures.clone(), videos: self.videos.clone(), sounds: self.sounds.clone() }
            }
            _ if self.start.is_some() || self.end.is_some() => Steer::Keyframes { start: self.start.clone(), end: self.end.clone() },
            _ => Steer::Words,
        }
    }

    /// A job with the settings recorded for a version (Use these settings, More like this).
    pub fn from_record(settings: &serde_json::Value) -> Option<Self> {
        serde_json::from_value(settings["job"].clone()).ok()
    }
}

fn capitalised(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// The kind of a reference, by its file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefKind {
    Picture,
    Video,
    Sound,
}

impl RefKind {
    pub fn of(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "bmp" => Some(Self::Picture),
            "mp4" | "webm" | "mov" | "avi" | "mkv" => Some(Self::Video),
            "wav" | "flac" | "mp3" | "ogg" | "m4a" => Some(Self::Sound),
            _ => None,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::Picture => "Picture",
            Self::Video => "Video",
            Self::Sound => "Audio",
        }
    }
}

/// `@name` in the words as H3's tags: the nth picture `<Picture n>`, the nth clip `<Video n>`, the nth sound
/// `<Audio n>`; `names` in the order the references were added. Longer names first, so `@knight2` isn't `@knight`.
pub fn tag_references(words: &str, names: &[(String, RefKind)]) -> String {
    let mut numbered: Vec<(String, String)> = Vec::new();
    let mut count = [0usize; 3];
    for (name, kind) in names {
        let i = *kind as usize;
        count[i] += 1;
        numbered.push((format!("@{name}"), format!("<{} {}>", kind.tag(), count[i])));
    }
    numbered.sort_by_key(|(n, _)| std::cmp::Reverse(n.len()));
    let mut out = words.to_string();
    for (at, tag) in numbered {
        out = out.replace(&at, &tag);
    }
    out
}

/// The sounds' tags moved on by the clips that have sound: sd.cpp gives those the first `<Audio n>`, and the separate
/// sounds follow.
fn after_soundtracks(prompt: &str, clips: usize) -> String {
    let mut out = prompt.to_string();
    if clips > 0 {
        for n in (1..=video::MAX_REF_SOUNDS).rev() {
            out = out.replace(&format!("<Audio {n}>"), &format!("<Audio {}>", n + clips));
        }
    }
    out
}

/// Where a run works: `<asset>/tmp/<version stem>/`, removed after.
pub(super) fn work_dir(lib: &Library, asset: &Asset, rel: &Path) -> PathBuf {
    let stem = rel.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    lib.dir(&asset.id).join("tmp").join(stem)
}

pub(super) fn h3(r: &Resolved, references: bool, fast: bool) -> Result<H3Files> {
    r.h3(references, fast)
        .map_err(|missing| anyhow::anyhow!("The Video studio needs MiniMax H3: {}. Open Setup to install it.", missing.join("; ")))
}

pub(super) fn engine(r: &Resolved) -> Result<PathBuf> {
    let sd = r.sd_cli.clone();
    if !sd.is_file() {
        bail!("The Video studio needs stable-diffusion.cpp: {} not found. {}", sd.display(), artlab_engines::catalog::ENGINES_GONE);
    }
    // A program of the person's own may be older; artlab's knows H3.
    if sd != r.sd_ultratex && !video::knows_h3(&sd) {
        bail!("{} doesn't know MiniMax H3 (it needs r1254 or later). Choose \"Use artlab's\" for sd-cli in Setup › Engines.", sd.display());
    }
    if !ffmpeg::available() {
        bail!("FFmpeg, which comes with artlab, doesn't run. {}", artlab_engines::catalog::ENGINES_GONE);
    }
    Ok(sd)
}

/// How a run samples with the set in use (docs/setup-and-models.md#model-sets): steps, flow shift, sigmas. Fast: the set's Fast recipe
/// (Default: HyperFlow H3 Flash at 6 steps on its own schedule, docs/video-studio.md#fast-is-hyperflow-h3-flash); else the job's steps or
/// the set's Standard ones at the engine's shift.
pub(super) fn schedule(r: &Resolved, job: &VideoJob) -> (u32, Option<f32>, Vec<f32>) {
    let recipe = r.recipe(SetModel::H3);
    let draw = if job.fast { &recipe.fast.draw } else { &recipe.standard };
    let steps = job.steps_in(&recipe);
    let mut sigmas =
        if job.fast || job.steps.is_none() { draw.sigmas.clone().filter(|s| s.len() > 1).unwrap_or_default() } else { Vec::new() };
    if job.fast && sigmas.is_empty() && r.h3_fast_is_flash() {
        sigmas = artlab_core::model_sets::hyperflow_sigmas(steps).map(<[f32]>::to_vec).unwrap_or_default();
    }
    (steps, draw.shift, sigmas)
}

/// The set in use's name, for the record.
pub(super) fn set_name(r: &Resolved) -> String {
    r.set(SetModel::H3).name.clone()
}

/// The LoRAs of a run: the set's Fast LoRA when its Fast is a LoRA of the person's (none with HyperFlow or built
/// in), then the person's.
pub(super) fn loras(r: &Resolved, job: &VideoJob) -> Result<Vec<(PathBuf, f32)>> {
    let mut out = Vec::new();
    if job.fast {
        out.extend(r.h3_fast_lora().map_err(anyhow::Error::msg)?);
    }
    for (p, k) in &job.loras {
        if !p.is_file() {
            bail!("The LoRA {} isn't there any more.", p.display());
        }
        out.push((p.clone(), *k));
    }
    Ok(out)
}

/// Turn the engine's clip into the version: MP4 with metadata, a poster, the record; the asset's step is Done.
#[allow(clippy::too_many_arguments)]
pub(super) async fn keep(
    lib: &Library,
    asset: &Asset,
    rel: &Path,
    raw: &Path,
    convert: bool,
    words: &str,
    rec_settings: serde_json::Value,
    licence: &[&str],
    models: Vec<ModelFile>,
    inputs: Vec<PathBuf>,
    started: std::time::Instant,
    log: &Path,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let out = lib.abs(asset, rel);
    if convert {
        ffmpeg::run(&ffmpeg::to_mp4(raw, &out, &ffmpeg::metadata(&asset.name, words)), log, cancel).await?;
    } else {
        std::fs::rename(raw, &out)?;
    }
    let probe = ffmpeg::probe(&out)?;
    // The poster: a third of the way in (the first frame is often the start picture itself).
    ffmpeg::run_now(&ffmpeg::frame(&out, Some(probe.seconds / 3.0), &poster_of(&out))).ok();
    let mut settings = rec_settings;
    settings["seconds"] = serde_json::json!(probe.seconds);
    settings["width"] = serde_json::json!(probe.width);
    settings["height"] = serde_json::json!(probe.height);
    settings["frames"] = serde_json::json!(probe.frames);
    settings["sound"] = serde_json::json!(probe.has_sound);
    if probe.has_sound {
        settings["lufs"] = serde_json::json!(ffmpeg::loudness(&out));
    }
    if settings["ai_generated"].is_null() {
        settings["ai_generated"] = serde_json::json!(true);
    }
    let mut rec = Record::new("video", "stable-diffusion.cpp sd-cli", FileRef::of(&out)?, licence, settings);
    rec.models = models;
    for i in inputs.iter().filter(|p| p.is_file()) {
        rec.inherit_licences(i);
        rec.inputs.push(FileRef::of(i)?);
    }
    let secs = started.elapsed().as_secs_f64();
    rec.seconds = Some(secs);
    rec.write()?;
    let mut a = lib.load(&asset.id).unwrap_or_else(|_| asset.clone());
    lib.set_step(&mut a, Step::Video, StepState::Done, Some(rel.to_path_buf()), Some(secs))?;
    tracing::info!("made {:.1} s of video in {secs:.0} s", probe.seconds);
    Ok(out)
}

/// A version's poster frame (`video-2.mp4` → `video-2-poster.jpg`, which travels with the version).
pub fn poster_of(clip: &Path) -> PathBuf {
    let stem = clip.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    clip.with_file_name(format!("{stem}-poster.jpg"))
}

pub(super) fn model_files(f: &H3Files, loras: &[(PathBuf, f32)]) -> Vec<ModelFile> {
    let mut m = vec![
        ModelFile { role: "video transformer".into(), file: f.transformer.display().to_string(), sha256: None },
        ModelFile { role: "text encoder".into(), file: f.encoder.display().to_string(), sha256: None },
        ModelFile { role: "video VAE".into(), file: f.vae.display().to_string(), sha256: None },
        ModelFile { role: "sound VAE".into(), file: f.audio_vae.display().to_string(), sha256: None },
    ];
    m.extend(loras.iter().map(|(p, k)| ModelFile { role: format!("LoRA ×{k:.2}"), file: p.display().to_string(), sha256: None }));
    m
}

/// Make one try into `asset` (a video asset): a new Video version, which becomes the one in use.
pub async fn run(
    r: &Resolved,
    _s: &Settings,
    lib: &Library,
    asset: &Asset,
    job: &VideoJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let r = &r.with_set(SetModel::H3, job.set.as_deref());
    match job.tool {
        VideoTool::Generate | VideoTool::References => generate(r, lib, asset, job, on, cancel).await,
        VideoTool::Extend => extend(r, lib, asset, job, on, cancel).await,
        VideoTool::Edit => super::video_edit::run(r, lib, asset, job, on, cancel).await,
        VideoTool::Upscale if job.quick => quick_upscale(r, lib, asset, job, on, cancel).await,
        VideoTool::Upscale => upscale(r, lib, asset, job, on, cancel).await,
    }
}

async fn generate(r: &Resolved, lib: &Library, asset: &Asset, job: &VideoJob, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let refs = job.tool == VideoTool::References;
    let sd = engine(r)?;
    let files = h3(r, refs, job.fast)?;
    let loras = loras(r, job)?;
    let (width, height) = job.size();
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let hires = if job.upscale {
        let (dir, name) = r.h3_upscaler().context("Upscale needs the latent upscaler (install minimax-h3-upscaler in Setup).")?;
        if matches!(job.steer(), Steer::Keyframes { .. }) {
            bail!("Upscale can't run in the same pass as a start or end picture: make the clip, then use Finish › Upscale.");
        }
        let (w, h) = video::size_for(&format!("{width}:{height}"), 768.max(job.short));
        Some(Hires { width: w, height: h, steps: 4, strength: 0.45, upscaler_dir: dir, upscaler: name })
    } else {
        None
    };
    let mut req = VideoRequest {
        prompt: job.prompt(),
        width,
        height,
        frames: video::frames_for(job.seconds),
        seed,
        steps: schedule(r, job).0,
        flow_shift: schedule(r, job).1,
        sigmas: schedule(r, job).2,
        loras: loras.clone(),
        steer: job.steer(),
        hires,
        silent: job.silent,
        preview: None,
    };
    video::check(&req)?;
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, Step::Video, ".mp4");
    let work = work_dir(lib, asset, &rel);
    std::fs::create_dir_all(&work)?;
    let log = super::log_path(lib, asset, &rel);
    let made = async {
        let mut with_sound = 0;
        if let Steer::References { videos, .. } = &mut req.steer {
            for (k, v) in videos.iter_mut().enumerate() {
                let p = ffmpeg::probe(v)?;
                // sd.cpp refuses a clip over 256 MiB of decoded frames (9 s at 480p, 3.5 s at 768p).
                if let Some(size) = video::ref_clip_size(p.width, p.height, p.frames) {
                    let small = work.join(format!("clip-{k}.mp4"));
                    ffmpeg::run(&ffmpeg::smaller_clip(v, size, &small), &log, cancel).await?;
                    *v = small;
                }
                with_sound += p.has_sound as usize;
            }
        }
        // sd.cpp reads the pictures itself (stb_image) and would take a sideways phone photo as it is stored.
        match &mut req.steer {
            Steer::Keyframes { start, end } => {
                for (name, p) in [("start", start), ("end", end)] {
                    if let Some(p) = p {
                        *p = artlab_geo::picture::upright(p, &work, name)?;
                    }
                }
            }
            Steer::References { pictures, .. } => *pictures = artlab_geo::picture::upright_all(pictures, &work, "picture")?,
            _ => {}
        }
        req.prompt = after_soundtracks(&req.prompt, with_sound);
        let tags = video::link_loras(&loras, &work.join("loras"))?;
        let raw = work.join("raw.avi");
        let inv = video::command(&sd, &files, &req, &raw, (!loras.is_empty()).then(|| work.join("loras")).as_deref(), &tags);
        video::run(&inv, if req.hires.is_some() { video::Passes::WithUpscale } else { video::Passes::One }, &log, on, cancel).await?;
        if !raw.is_file() {
            bail!("stable-diffusion.cpp finished without writing the clip. See {}", log.display());
        }
        on(artlab_engines::Progress::new("Saving the video", Some(0.99)));
        let settings = serde_json::json!({
            "tool": job.tool, "job": VideoJob { seed: Some(seed), ..job.clone() },
            "prompt": req.prompt, "seed": seed, "steps": req.steps, "flow_shift": req.flow_shift, "fast": job.fast, "model_set": set_name(r),
            "seconds_asked": job.seconds, "upscaled_to": req.hires.as_ref().map(|h| [h.width, h.height]),
            "video_model": if refs { "MiniMax H3 Ref2VA" } else { "MiniMax H3 FL2VA" },
        });
        let inputs: Vec<PathBuf> = [job.start.clone(), job.end.clone()]
            .into_iter()
            .flatten()
            .chain(job.pictures.iter().cloned())
            .chain(job.videos.iter().cloned())
            .chain(job.sounds.iter().cloned())
            .collect();
        keep(
            lib,
            asset,
            &rel,
            &raw,
            true,
            &job.typed_words(),
            settings,
            &["minimax-h3", "stable-diffusion.cpp", "ffmpeg"],
            model_files(&files, &loras),
            inputs,
            started,
            &log,
            cancel,
        )
        .await
    }
    .await;
    std::fs::remove_dir_all(&work).ok();
    made.map(|_| rel)
}

/// The version `index` of a video asset, and its record's settings.
pub(super) fn source(lib: &Library, asset: &Asset, index: Option<usize>) -> Result<(PathBuf, String, serde_json::Value)> {
    if asset.want != Want::Video {
        bail!("{} isn't a video", asset.name);
    }
    let rec = asset.step(Step::Video).context("this video has no versions yet")?;
    let index = index.unwrap_or(rec.versions.len().saturating_sub(1));
    let rel = rec.versions.get(index).context("no such version")?.clone();
    let path = lib.abs(asset, &rel);
    let settings = Record::read(&path).map(|r| r.settings).unwrap_or_default();
    Ok((path, format!("v{}", rec.number(index)), settings))
}

/// The clip Extend, Edit and Upscale start from: width, height and frames (None for the tools without one).
pub(crate) fn source_size(lib: &Library, asset: &Asset, job: &VideoJob) -> Option<(u32, u32, u32)> {
    if matches!(job.tool, VideoTool::Generate | VideoTool::References) {
        return None;
    }
    let p = ffmpeg::probe(&source(lib, asset, job.from).ok()?.0).ok()?;
    Some((p.width, p.height, p.frames))
}

/// The words a version was made from, as the person typed them (its job's), for the file's "AI-generated" comment;
/// the prompt in H3's form only if the record has no job.
pub(super) fn shown_words(settings: &serde_json::Value) -> String {
    serde_json::from_value::<VideoJob>(settings["job"].clone())
        .ok()
        .map(|j| j.typed_words())
        .filter(|w| !w.is_empty())
        .unwrap_or_else(|| VideoJob { words: settings["prompt"].as_str().unwrap_or("").into(), ..Default::default() }.typed_words())
}

/// Whether a version was made by H3 (everything but an imported clip, and what FFmpeg alone made of one).
fn generated(settings: &serde_json::Value) -> bool {
    settings["ai_generated"].as_bool().unwrap_or(true)
}

/// The metadata of a file made from a version without H3: "AI-generated" only where it is true.
fn own_metadata(title: &str, settings: &serde_json::Value) -> Vec<(String, String)> {
    if generated(settings) { ffmpeg::metadata(title, &shown_words(settings)) } else { ffmpeg::plain_metadata(title) }
}

/// What a clip of the person's own is, before it is brought in: an error in plain words when it isn't a video.
pub fn importable(src: &Path) -> Result<()> {
    let p = ffmpeg::probe(src).with_context(|| format!("{} isn't a video FFmpeg can read", src.display()))?;
    if p.frames < 2 || p.width == 0 {
        bail!("{} isn't a video (a single picture?)", src.display());
    }
    Ok(())
}

/// A clip of the person's own as the next version of `asset_id`: copied when it already is as the Library keeps clips
/// (H.264 MP4 at 24 fps), else converted. FFmpeg only, no GPU.
pub async fn import(lib: &Library, asset_id: &str, src: &Path, cancel: &CancellationToken) -> Result<PathBuf> {
    let asset = lib.load(asset_id)?;
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(&asset, Step::Video, ".mp4");
    let out = lib.abs(&asset, &rel);
    let info = ffmpeg::probe_json(src)?;
    let copied = ffmpeg::as_kept(&info);
    if copied {
        tokio::fs::copy(src, &out).await.with_context(|| format!("copying {}", src.display()))?;
    } else if let Err(e) = ffmpeg::run(&ffmpeg::import(src, &out), &super::log_path(lib, &asset, &rel), cancel).await {
        std::fs::remove_file(&out).ok();
        return Err(e);
    }
    let p = ffmpeg::probe(&out)?;
    ffmpeg::run_now(&ffmpeg::frame(&out, Some(p.seconds / 3.0), &poster_of(&out))).ok();
    // A clip artlab saved before says so in its comment.
    let ai = ffmpeg::comment(&info).is_some_and(|c| c.starts_with("AI-generated"));
    let mut rec = Record::new(
        "video",
        "FFmpeg",
        FileRef::of(&out)?,
        &["ffmpeg"],
        serde_json::json!({
            "tool": "import", "original": src.display().to_string(), "converted": !copied,
            "seconds": p.seconds, "width": p.width, "height": p.height, "frames": p.frames, "sound": p.has_sound,
            "lufs": if p.has_sound { ffmpeg::loudness(&out) } else { None }, "ai_generated": ai,
        }),
    );
    let secs = started.elapsed().as_secs_f64();
    rec.seconds = Some(secs);
    rec.write()?;
    let mut asset = lib.load(asset_id)?;
    lib.set_step(&mut asset, Step::Video, StepState::Done, Some(rel.clone()), Some(secs))?;
    Ok(rel)
}

/// The prompt helper's job for Extend: the idea, what `clip` was made from and its last frame, where the new part
/// starts (docs/video-studio.md).
pub fn next_words(lib: &Library, clip: &Path, idea: &str, seconds: f32) -> Result<super::words::WordsJob> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let settings = Record::read(clip).map(|r| r.settings).unwrap_or_default();
    let work = lib.words_work();
    std::fs::create_dir_all(&work)?;
    let last = work.join(format!("extend-last-{}-{}.png", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    ffmpeg::run_now(&ffmpeg::frame(clip, None, &last)).context("reading the clip's last frame")?;
    let silent = settings["sound"].as_bool() == Some(false);
    let secs = video::seconds_of(video::frames_for(seconds));
    let text = super::words::video_next_ask(idea, secs, silent, settings["prompt"].as_str().unwrap_or(""));
    Ok(super::words::WordsJob { task: super::words::WordsTask::VideoWords, text, pictures: vec![last], ..Default::default() })
}

/// Continue a version: a new part that starts on its last frame (H3's start picture), joined to it.
///
/// Not sd.cpp's continuation (carrying the clip's last latents into the new run, docs/video-studio.md#extend): with this build H3 cut
/// to a new shot right after the carried frames every time (22, 39 or 5 frames, Fast or 20 full steps, and sd.cpp's own
/// template too); from the last frame it went on in the same shot. The new part's sound starts fresh, so the two
/// sounds meet with short fades (40 ms), kept in time with the picture.
async fn extend(r: &Resolved, lib: &Library, asset: &Asset, job: &VideoJob, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let sd = engine(r)?;
    let files = h3(r, false, job.fast)?;
    let loras = loras(r, job)?;
    if job.words.trim().is_empty() {
        bail!("Say what happens next.");
    }
    let (src, from, src_settings) = source(lib, asset, job.from)?;
    let probe = ffmpeg::probe(&src)?;
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, Step::Video, ".mp4");
    let work = work_dir(lib, asset, &rel);
    std::fs::create_dir_all(&work)?;
    let log = super::log_path(lib, asset, &rel);
    let prompt = job.continuing(src_settings["prompt"].as_str().unwrap_or(""));
    let (width, height) = video::extend_size(probe.width, probe.height);
    // A muted version goes on silent.
    let silent = job.silent || !probe.has_sound;
    let made = async {
        let last = work.join("last.png");
        ffmpeg::run(&ffmpeg::frame(&src, None, &last), &log, cancel).await?;
        let req = VideoRequest {
            prompt: prompt.clone(),
            width,
            height,
            // One frame more: the first is the clip's last again and is left out.
            frames: video::frames_for(job.seconds + video::seconds_of(1)),
            seed,
            steps: schedule(r, job).0,
            flow_shift: schedule(r, job).1,
            sigmas: schedule(r, job).2,
            loras: loras.clone(),
            steer: Steer::Keyframes { start: Some(last.clone()), end: None },
            hires: None,
            silent,
            preview: None,
        };
        video::check(&req)?;
        let tags = video::link_loras(&loras, &work.join("loras"))?;
        let part = work.join("part.avi");
        let inv = video::command(&sd, &files, &req, &part, (!loras.is_empty()).then(|| work.join("loras")).as_deref(), &tags);
        video::run(&inv, video::Passes::One, &log, on, cancel).await?;
        if !part.is_file() {
            bail!("stable-diffusion.cpp finished without writing the new part. See {}", log.display());
        }
        on(artlab_engines::Progress::new("Joining the clip and the new part", Some(0.99)));
        let joined = work.join("joined.mp4");
        let meta = ffmpeg::metadata(&asset.name, &format!("{} Then: {}", shown_words(&src_settings), job.typed_words()));
        ffmpeg::run(
            &ffmpeg::join_continuing(&src, probe.seconds, &part, (probe.width, probe.height), !silent, &joined, &meta),
            &log,
            cancel,
        )
        .await?;
        let settings = serde_json::json!({
            "tool": "extend", "from": from, "job": VideoJob { seed: Some(seed), ..job.clone() },
            "prompt": prompt.clone(), "seed": seed, "steps": schedule(r, job).0, "fast": job.fast, "model_set": set_name(r), "seconds_added": job.seconds,
            "first_words": src_settings["prompt"].clone(), "video_model": "MiniMax H3 FL2VA",
        });
        keep(
            lib,
            asset,
            &rel,
            &joined,
            false,
            &job.typed_words(),
            settings,
            &["minimax-h3", "stable-diffusion.cpp", "ffmpeg"],
            model_files(&files, &loras),
            vec![src.clone()],
            started,
            &log,
            cancel,
        )
        .await
    }
    .await;
    std::fs::remove_dir_all(&work).ok();
    made.map(|_| rel)
}

/// A version again at a larger size, keeping its sound (docs/video-studio.md#redrawing-in-1080p-and-1440p). Two ways, one script
/// (`h3-upscale.dgl`):
/// - by a factor (1.2–2×, for 480p clips): the learned latent upscaler, then the last 4 steps of a 9-step schedule
///   (the Turbo LoRA's when Fast);
/// - to 1080p or 1440p (`job.to`, for 768p clips): the latent upscaler, then Open-H3-Regenerate-2K's LoRA and fixed
///   sigmas, 2 steps from σ 0.7 (keeps the take) or 3 from σ 0.909 (`job.redraw`: details drawn anew).
///
/// sd.cpp's DGL reads at most 256 MiB of frames a file, so the clip goes in as parts (`video::clip_parts`) and its
/// sound as a small copy of the whole clip.
async fn upscale(r: &Resolved, lib: &Library, asset: &Asset, job: &VideoJob, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let sd = engine(r)?;
    // Full H3 either way: Regenerate-2K is a LoRA for it, and the factor pass was tuned with the Turbo LoRA.
    let files = h3(r, false, false)?;
    let (up_dir, up_name) = r.h3_upscaler().context("Upscale needs the latent upscaler (install minimax-h3-upscaler in Setup).")?;
    let (src, from, src_settings) = source(lib, asset, job.from)?;
    let probe = ffmpeg::probe(&src)?;
    let short = probe.width.min(probe.height);
    let regen = match job.to {
        Some(to) => {
            let lora =
                r.h3_regen2k().context("Upscale to 1080p or 1440p needs Open-H3-Regenerate-2K (install minimax-h3-regen2k in Setup).")?;
            if short < video::REGEN_FROM {
                bail!(
                    "Upscale to {to}p starts from a 768p version; this one is {}×{}. Make it 768p first (Upscale by a factor), or generate at Full size.",
                    probe.width,
                    probe.height
                );
            }
            if to <= short {
                bail!("This version is already {}×{}.", probe.width, probe.height);
            }
            Some((to, lora))
        }
        None => None,
    };
    let (tw, th) = match regen {
        Some((to, _)) => video::scaled_size(probe.width, probe.height, to as f32 / short as f32),
        None => video::scaled_size(probe.width, probe.height, job.scale.clamp(1.2, 2.0)),
    };
    // Regenerate-2K's LoRA already holds the Turbo LoRA (merged): nothing else goes on top of it.
    let loras = match &regen {
        Some((_, lora)) => vec![(lora.clone(), 1.0)],
        None if job.fast && r.h3_fast_is_flash() => {
            let turbo = r
                .h3_turbo()
                .context("Fast in Upscale needs the MiniMax H3 Turbo LoRA (install minimax-h3-turbo in Setup), or switch Fast off.")?;
            let mut own = loras(r, &VideoJob { fast: false, ..job.clone() })?;
            own.insert(0, (turbo, 1.0));
            own
        }
        None => loras(r, job)?,
    };
    let sigmas: Option<&[f64]> = regen.as_ref().map(|_| if job.redraw { &video::REGEN_REDRAW[..] } else { &video::REGEN_KEEP[..] });
    let prompt = match (job.words.trim(), src_settings["prompt"].as_str().unwrap_or("").trim()) {
        // An imported clip has no words of its own.
        ("", "") => "integrated_multimodal_description: [Shot 1] The same clip, sharp and detailed.".to_string(),
        // An edit's words name a source clip this pass doesn't get.
        ("", made) => super::video_edit::plain(made),
        _ => job.prompt(),
    };
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, Step::Video, ".mp4");
    let work = work_dir(lib, asset, &rel);
    std::fs::create_dir_all(&work)?;
    let log = super::log_path(lib, asset, &rel);
    let made = async {
        on(artlab_engines::Progress::new("Reading the clip", Some(0.01)));
        let mut parts = Vec::new();
        for (k, (first, count)) in video::clip_parts(probe.width, probe.height, probe.frames).into_iter().enumerate() {
            let part = work.join(format!("part-{k}.avi"));
            ffmpeg::run(&ffmpeg::part(&src, first, count, &part), &log, cancel).await?;
            parts.push(part.to_string_lossy().into_owned());
        }
        let carrier = work.join("sound.avi");
        ffmpeg::run(&ffmpeg::sound_carrier(&src, probe.has_sound, &carrier), &log, cancel).await?;
        let script = work.join("h3-upscale.dgl");
        std::fs::write(&script, video::UPSCALE_DGL)?;
        let big = work.join("big.avi");
        let mut vars = vec![
            ("hires_model_path", DglValue::path(&up_dir.join(&up_name))),
            ("source_parts", DglValue::Texts(parts)),
            ("sound_path", DglValue::path(&carrier)),
            ("output_path", DglValue::path(&big)),
            ("prompt", DglValue::Text(prompt.clone())),
            ("seed", DglValue::Int(seed as i64)),
            ("target_width", DglValue::Int(tw as i64)),
            ("target_height", DglValue::Int(th as i64)),
            ("video_shift", DglValue::Num(if job.fast || regen.is_some() { video::FAST_SHIFT as f64 } else { 12.0 })),
        ];
        if let Some(sig) = sigmas {
            vars.push(("fixed_sigmas", DglValue::Text("true".into())));
            vars.push(("sigma_list", DglValue::Nums(sig.to_vec())));
        }
        if let Some(b) = video::attn_budget(tw, th, probe.frames, video::Conditions::default()) {
            vars.push(("model_args", DglValue::Text(format!("minimax_h3_attn_chunk_budget={b:.3}"))));
        }
        let inv = video::dgl_command(&sd, &script, &files, &loras, &vars);
        video::run(&inv, video::Passes::UpscaleOnly, &log, on, cancel).await?;
        if !big.is_file() {
            bail!("stable-diffusion.cpp finished without writing the larger clip. See {}", log.display());
        }
        on(artlab_engines::Progress::new("Saving the video", Some(0.99)));
        let both = work.join("both.mp4");
        ffmpeg::run(&ffmpeg::with_sound_of(&big, &src, &both, &ffmpeg::metadata(&asset.name, &shown_words(&src_settings))), &log, cancel)
            .await?;
        let mut job = job.clone();
        job.seed = Some(seed);
        let method = match (&regen, job.redraw) {
            (Some(_), false) => "Open-H3-Regenerate-2K, keep the take (2 steps from 0.7)",
            (Some(_), true) => "Open-H3-Regenerate-2K, redraw details (3 steps from 0.909)",
            (None, _) => "latent upscaler and 4 steps",
        };
        let settings = serde_json::json!({
            "tool": "upscale", "from": from, "job": job, "prompt": prompt, "seed": seed, "fast": job.fast, "model_set": set_name(r),
            "size_before": [probe.width, probe.height], "upscaled_to": [tw, th], "method": method, "sigmas": sigmas,
            "video_model": if regen.is_some() { "MiniMax H3 FL2VA + latent upscaler + Open-H3-Regenerate-2K" } else { "MiniMax H3 FL2VA + latent upscaler" },
        });
        let mut models = model_files(&files, &loras);
        models.push(ModelFile { role: "latent upscaler".into(), file: up_dir.join(&up_name).display().to_string(), sha256: None });
        let mut licences = vec!["minimax-h3", "h3-latent-upscaler", "stable-diffusion.cpp", "ffmpeg"];
        if regen.is_some() {
            licences.push("open-h3-regen2k");
        }
        keep(lib, asset, &rel, &both, false, &prompt, settings, &licences, models, vec![src.clone()], started, &log, cancel).await
    }
    .await;
    std::fs::remove_dir_all(&work).ok();
    made.map(|_| rel)
}

/// A version again at a larger size, the quick way (docs/video-studio.md#quick-upscale): RelayVSR ×2 samples every 15th frame once and
/// a small decoder makes the frames between, minutes instead of the better part of an hour. The take stays as it is,
/// only sharper; colours and sound are the clip's own. Needs no MiniMax H3, so any clip will do.
async fn quick_upscale(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    job: &VideoJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let sd = engine(r)?;
    let (dit, vae) = r.relayvsr().context("Quick upscale needs RelayVSR (install relayvsr in Setup).")?;
    let (src, from, src_settings) = source(lib, asset, job.from)?;
    let probe = ffmpeg::probe(&src)?;
    let (w, h) = (probe.width, probe.height);
    let short = w.min(h);
    if w * h > video::QUICK_MOST_PIXELS {
        bail!("Quick upscale takes clips up to 768p; this one is {w}×{h}.");
    }
    if probe.frames < 2 {
        bail!("This clip has a single frame.");
    }
    let to = match job.to {
        Some(to) if short < video::REGEN_FROM => {
            bail!("Quick upscale doubles the size: this {w}×{h} clip can't reach {to}p. Leave the size out for twice its own.")
        }
        None if short >= video::REGEN_FROM => Some(1440),
        to => to,
    };
    let (tw, th) = video::quick_size(w, h, to);
    let (stretches, group) = video::quick_stretches(w, h, probe.frames);
    let n = stretches.len();
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(asset, Step::Video, ".mp4");
    let work = work_dir(lib, asset, &rel);
    let made_dir = work.join("made");
    std::fs::create_dir_all(&made_dir)?;
    let log = super::log_path(lib, asset, &rel);
    let made = async {
        on(artlab_engines::Progress::new("Reading the clip", Some(0.01)));
        let keys = work.join("keyframes.avi");
        ffmpeg::run(&ffmpeg::quick_keyframes(&src, probe.frames, &keys), &log, cancel).await?;
        let mut paths = Vec::new();
        for (k, &(first, count)) in stretches.iter().enumerate() {
            let p = work.join(format!("stretch-{k}.avi"));
            ffmpeg::run(&ffmpeg::part(&src, first, count, &p), &log, cancel).await?;
            paths.push(p.to_string_lossy().into_owned());
        }
        let script = work.join("quick-upscale.dgl");
        std::fs::write(&script, video::QUICK_DGL)?;
        let inv = video::dgl_run(
            &sd,
            &script,
            &[
                ("dit_path", DglValue::path(&dit)),
                ("vae_path", DglValue::path(&vae)),
                ("keyframes_path", DglValue::path(&keys)),
                ("stretch_paths", DglValue::Texts(paths)),
                ("stretches", DglValue::Ints((0..n as i64).collect())),
                // One keyframe more than stretches.
                ("groups", DglValue::Ints((0..=n as i64).step_by(group as usize).collect())),
                ("group_size", DglValue::Int(group as i64)),
                ("output_path", DglValue::path(&made_dir.join("made-%05d.avi"))),
                ("seed", DglValue::Int(seed as i64)),
            ],
        );
        video::run(&inv, video::Passes::Quick(n as u32), &log, on, cancel).await?;
        let mut pieces: Vec<PathBuf> = std::fs::read_dir(&made_dir)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        pieces.sort();
        if pieces.len() != n {
            bail!("stable-diffusion.cpp wrote {} of {n} parts of the larger clip. See {}", pieces.len(), log.display());
        }
        on(artlab_engines::Progress::new("Saving the video", Some(0.92)));
        let list = work.join("made.txt");
        // Names only, read from the list's own folder: an asset path with a quote in it can't break the list.
        let names: String = pieces.iter().filter_map(|p| p.file_name()).map(|f| format!("file 'made/{}'\n", f.to_string_lossy())).collect();
        std::fs::write(&list, names)?;
        let whole = work.join("whole.mp4");
        let meta = own_metadata(&asset.name, &src_settings);
        ffmpeg::run(&ffmpeg::quick_join(&list, &src, (w, h), (tw, th), &whole, &meta), &log, cancel).await?;
        let got = ffmpeg::probe(&whole)?.frames;
        if got != probe.frames {
            bail!("The larger clip has {got} frames instead of {}. See {}", probe.frames, log.display());
        }
        let job = VideoJob { seed: Some(seed), to, ..job.clone() };
        let settings = serde_json::json!({
            "tool": "upscale", "from": from, "job": job, "prompt": src_settings["prompt"], "seed": seed,
            "size_before": [w, h], "upscaled_to": [tw, th], "method": "Quick (RelayVSR ×2)", "video_model": "RelayVSR ×2",
            "ai_generated": generated(&src_settings),
        });
        let file = |role: &str, p: &Path| ModelFile { role: role.into(), file: p.display().to_string(), sha256: None };
        let models = vec![file("video upscaler", &dit), file("video upscaler's decoder", &vae)];
        let licences = ["relayvsr", "stable-diffusion.cpp", "ffmpeg"];
        keep(lib, asset, &rel, &whole, false, "", settings, &licences, models, vec![src.clone()], started, &log, cancel).await
    }
    .await;
    std::fs::remove_dir_all(&work).ok();
    made.map(|_| rel)
}

/// Finish version `index` of a video asset (trim, loop, fades, soundtrack, loudness) with FFmpeg: a new version, the
/// one in use from now on. Seconds, not minutes; no GPU.
pub async fn finish(
    lib: &Library,
    asset_id: &str,
    index: usize,
    spec: &FinishSpec,
    cancel: &CancellationToken,
) -> Result<(Asset, PathBuf)> {
    let asset = lib.load(asset_id)?;
    let rec = asset.step(Step::Video).context("this video has no versions")?;
    if matches!(rec.state, StepState::Running | StepState::Queued) {
        bail!("A video is being made for it; wait for it to finish.");
    }
    let (src, from, src_settings) = source(lib, &asset, Some(index))?;
    let probe = {
        let p = src.clone();
        tokio::task::spawn_blocking(move || ffmpeg::probe(&p)).await??
    };
    spec.check(probe.seconds, probe.has_sound)?;
    let started = std::time::Instant::now();
    let rel = lib.next_version_path(&asset, Step::Video, ".mp4");
    let out = lib.abs(&asset, &rel);
    let log = super::log_path(lib, &asset, &rel);
    let meta = own_metadata(&asset.name, &src_settings);
    let made = async {
        if let Some(target) = spec.loudness {
            // Everything else first, then the gain that brings that to the target (peaks under -1 dBFS).
            ffmpeg::run(&ffmpeg::finish(&src, probe.seconds, probe.has_sound, spec, None, &out, &meta), &log, cancel).await?;
            let out_p = out.clone();
            let gain = tokio::task::spawn_blocking(move || ffmpeg::loudness_and_peak(&out_p))
                .await?
                .map(|(now, peak)| ffmpeg::level_gain(now, peak, target as f32));
            if let Some(g) = gain.filter(|g| g.abs() >= 0.1) {
                ffmpeg::run(&ffmpeg::finish(&src, probe.seconds, probe.has_sound, spec, Some(g), &out, &meta), &log, cancel).await?;
            }
            Ok(())
        } else {
            ffmpeg::run(&ffmpeg::finish(&src, probe.seconds, probe.has_sound, spec, None, &out, &meta), &log, cancel).await
        }
    }
    .await;
    if let Err(e) = made {
        std::fs::remove_file(&out).ok();
        return Err(e);
    }
    let out_p = out.clone();
    let (after, lufs) = tokio::task::spawn_blocking(move || -> Result<_> {
        let after = ffmpeg::probe(&out_p)?;
        ffmpeg::run_now(&ffmpeg::frame(&out_p, Some(after.seconds / 3.0), &poster_of(&out_p))).ok();
        let lufs = if after.has_sound { ffmpeg::loudness(&out_p) } else { None };
        Ok((after, lufs))
    })
    .await??;
    let mut settings = serde_json::json!({
        "tool": "finish", "from": from, "finish": spec, "done": spec.describe(),
        "seconds": after.seconds, "width": after.width, "height": after.height, "frames": after.frames, "sound": after.has_sound,
        "lufs": lufs,
        "ai_generated": generated(&src_settings),
    });
    // What the clip was made from, kept so Versions and "Use these settings" still know it.
    for k in ["prompt", "job", "seed", "video_model"] {
        settings[k] = src_settings[k].clone();
    }
    let mut rec = Record::new("video", "FFmpeg", FileRef::of(&out)?, &["ffmpeg", "artlab-video"], settings);
    rec.inherit_licences(&src);
    rec.inputs.push(FileRef::of(&src)?);
    if let ffmpeg::Soundtrack::Replace(p) | ffmpeg::Soundtrack::Mix(p, _) = &spec.soundtrack {
        rec.inherit_licences(p);
        rec.inputs.push(FileRef::of(p)?);
    }
    let secs = started.elapsed().as_secs_f64();
    rec.seconds = Some(secs);
    rec.write()?;
    let mut asset = lib.load(asset_id)?;
    lib.set_step(&mut asset, Step::Video, StepState::Done, Some(rel.clone()), Some(secs))?;
    Ok((asset, rel))
}

/// Save version `index` elsewhere: `.mp4` (a copy), `.webm`, `.wav` (the sound), a folder of PNG frames (no
/// extension), or `.png` with `sheet` (a sprite sheet of every `sheet`-th frame).
pub async fn save(lib: &Library, asset_id: &str, index: usize, out: &Path, sheet: Option<u32>, cancel: &CancellationToken) -> Result<()> {
    let asset = lib.load(asset_id)?;
    let (src, _, settings) = source(lib, &asset, Some(index))?;
    let log = lib.dir(&asset.id).join("logs").join("save.log");
    let ext = out.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    let inv = match (ext.as_str(), sheet) {
        ("mp4", _) => {
            std::fs::copy(&src, out).with_context(|| format!("copying to {}", out.display()))?;
            return Ok(());
        }
        ("webm", _) => ffmpeg::to_webm(&src, out, &own_metadata(&asset.name, &settings)),
        ("wav", _) => ffmpeg::sound(&src, out),
        ("png", Some(every)) => {
            let p = ffmpeg::probe(&src)?;
            anyhow::ensure!(p.frames > 0, "the clip has no frames");
            let n = p.frames.div_ceil(every.max(1)).max(1);
            let cols = ((n as f32).sqrt().ceil() as u32).max(1);
            ffmpeg::sprite_sheet(&src, every.max(1), cols, n.div_ceil(cols), 256, out)
        }
        ("", _) => {
            std::fs::create_dir_all(out)?;
            ffmpeg::frames(&src, out)
        }
        _ => bail!("Save as .mp4, .webm, .wav, a sprite sheet (.png) or a folder of frames."),
    };
    ffmpeg::run(&inv, &log, cancel).await
}

/// The version of a video asset that `path` is (its index), when it is one.
pub fn version_of(lib: &Library, asset: &Asset, path: &Path) -> Option<usize> {
    asset.step(Step::Video)?.versions.iter().position(|v| lib.abs(asset, v) == path)
}

#[cfg(test)]
mod tests {
    #[test]
    fn records_before_the_rename_still_read() {
        // Sharpen/Sharper became Upscale (docs/video-studio.md#redrawing-in-1080p-and-1440p); older records keep loading.
        let old: super::VideoJob = serde_json::from_str(r#"{"tool": "sharpen", "from": 0, "scale": 1.6}"#).unwrap();
        assert_eq!((old.tool, old.from, old.to), (super::VideoTool::Upscale, Some(0), None));
        let made: super::VideoJob = serde_json::from_str(r#"{"tool": "generate", "words": "a fox", "sharper": true}"#).unwrap();
        assert!(made.upscale);
        assert!(!old.quick, "records from before Quick");
        let new = serde_json::to_value(super::VideoJob { tool: super::VideoTool::Upscale, to: Some(1440), ..Default::default() }).unwrap();
        assert_eq!((new["tool"].as_str(), new["to"].as_u64()), (Some("upscale"), Some(1440)));
    }

    #[test]
    fn extend_words_say_it_is_the_same_shot() {
        let before = "integrated_multimodal_description: A red fox trots through fresh snow.\noverall_soundscape: crunching snow, wind";
        let job = VideoJob { tool: VideoTool::Extend, words: "The fox stops and looks into the camera".into(), ..Default::default() };
        let p = job.continuing(before);
        assert!(p.starts_with("integrated_multimodal_description: [Shot 1] The same shot continues without a cut"), "{p}");
        assert!(p.contains("So far: A red fox trots through fresh snow. Then: The fox stops and looks into the camera."), "{p}");
        assert!(p.contains("overall_soundscape: crunching snow, wind, continuing seamlessly"), "{p}");
        // Extending an extension: the clip ends on what was added last.
        let again = VideoJob { words: "It sits down".into(), sound: "silence".into(), ..job.clone() }.continuing(&p);
        assert!(again.contains("So far: The fox stops and looks into the camera. Then: It sits down."), "{again}");
        assert!(again.contains("overall_soundscape: silence") && !again.contains("continuing seamlessly, continuing"), "{again}");
    }

    use super::*;

    #[test]
    fn the_helpers_words_for_extend_stay_in_the_shot() {
        let mut j = super::VideoJob {
            words: "integrated_multimodal_description: [Shot 1] The fox stops.\noverall_soundscape: wind".into(),
            ..Default::default()
        };
        let p = j.continuing("");
        assert!(p.starts_with("integrated_multimodal_description: [Shot 1] The same shot continues without a cut"), "{p}");
        assert!(p.ends_with("The fox stops.\noverall_soundscape: wind"), "{p}");
        j.words = p.clone();
        assert_eq!(j.continuing(""), p, "said once");
    }

    #[test]
    fn prompt_in_h3_form() {
        let job = VideoJob {
            words: "An old fisherman mends a net on a pier at dawn".into(),
            sound: "gulls, small waves against wood".into(),
            music: "a quiet accordion".into(),
            lines: vec![Line { who: "the fisherman".into(), language: "German".into(), words: "Heute wird ein guter Tag.".into() }],
            ..Default::default()
        };
        assert_eq!(
            job.prompt(),
            "integrated_multimodal_description: An old fisherman mends a net on a pier at dawn. The fisherman says: <d>[German] Heute wird ein guter Tag.</d>\noverall_soundscape: gulls, small waves against wood\nnon_diegetic_music: a quiet accordion"
        );
        let silent = VideoJob { silent: true, ..job.clone() };
        assert!(!silent.prompt().contains("overall_soundscape"));
        let form = VideoJob { words: "integrated_multimodal_description: [Shot 1] x".into(), sound: "y".into(), ..Default::default() };
        assert_eq!(form.prompt(), "integrated_multimodal_description: [Shot 1] x", "the helper's form goes through");
        assert_eq!(VideoJob::default().steps(), video::FAST_STEPS);
        assert_eq!(VideoJob { fast: false, ..Default::default() }.steps(), video::FULL_STEPS);
        assert_eq!(VideoJob::default().size(), (864, 480));
    }

    #[test]
    fn references_become_tags() {
        let names = vec![
            ("knight".to_string(), RefKind::Picture),
            ("castle".to_string(), RefKind::Picture),
            ("theme".to_string(), RefKind::Sound),
            ("knight2".to_string(), RefKind::Picture),
        ];
        assert_eq!(
            tag_references("@knight rides to @castle with @knight2, music @theme", &names),
            "<Picture 1> rides to <Picture 2> with <Picture 3>, music <Audio 1>"
        );
        assert_eq!(after_soundtracks("<Audio 1>, <Audio 2> under <Video 1>", 1), "<Audio 2>, <Audio 3> under <Video 1>");
        assert_eq!(after_soundtracks("<Audio 1>", 0), "<Audio 1>");
        assert_eq!(RefKind::of(Path::new("a/b.WAV")), Some(RefKind::Sound));
        assert_eq!(RefKind::of(Path::new("a/b.mp4")), Some(RefKind::Video));
    }

    #[test]
    fn prompts_read_as_words() {
        let p = "integrated_multimodal_description: A knight waves. The knight says: <d>[German] Hallo!</d>\noverall_soundscape: wind\nnon_diegetic_music: a lute";
        assert_eq!(VideoJob::readable_prompt(p), "A knight waves. The knight says: “Hallo!” (German)\nSound: wind\nMusic: a lute");
        assert_eq!(VideoJob::readable_prompt("a fox in snow"), "a fox in snow");
    }

    #[test]
    fn a_new_video_is_named_by_the_typed_words() {
        let refs =
            VideoJob { words: "<Picture 1> stands in a hall".into(), typed: "@knight stands in a hall".into(), ..Default::default() };
        assert_eq!(refs.typed_words(), "@knight stands in a hall");
        let form = VideoJob {
            words: "integrated_multimodal_description: [Shot 1] A fox trots. [Shot 2, 3s] It stops.\noverall_soundscape: wind".into(),
            ..Default::default()
        };
        assert_eq!(form.typed_words(), "A fox trots. It stops.");
        let plain = VideoJob { words: "  a fox in snow ".into(), ..Default::default() };
        assert_eq!(plain.typed_words(), "a fox in snow");
    }

    #[test]
    fn a_job_survives_its_record() {
        let job = VideoJob {
            words: "a fox".into(),
            seed: Some(9),
            start: Some("/p/a.png".into()),
            loras: vec![("/l/x.safetensors".into(), 0.7)],
            ..Default::default()
        };
        let settings = serde_json::json!({ "tool": "generate", "job": job });
        assert_eq!(VideoJob::from_record(&settings), Some(job));
        assert_eq!(poster_of(Path::new("/a/video-2.mp4")), PathBuf::from("/a/video-2-poster.jpg"));
    }

    /// Finish on a made-up clip, as a version with a record (skipped without FFmpeg).
    #[tokio::test]
    async fn finish_makes_a_version() {
        if !ffmpeg::available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path()).with_trash(dir.path().join("trash"));
        let mut a = lib.create(artlab_core::Have::Idea, Want::Video, "a test", "a test", 1, vec![Step::Video]).unwrap();
        let rel = lib.next_version_path(&a, Step::Video, ".mp4");
        assert_eq!(rel, PathBuf::from("video-1.mp4"));
        let src = lib.abs(&a, &rel);
        let inv = artlab_engines::process::Invocation::new(ffmpeg::program("ffmpeg"))
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x192:rate=24:duration=5"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=5", "-shortest", "-c:v", "libx264", "-c:a", "aac"])
            .arg(&src);
        ffmpeg::run_now(&inv).unwrap();
        let settings = serde_json::json!({ "tool": "generate", "prompt": "integrated_multimodal_description: a test", "seed": 3 });
        Record::new("video", "stable-diffusion.cpp sd-cli", FileRef::of(&src).unwrap(), &["minimax-h3"], settings).write().unwrap();
        lib.set_step(&mut a, Step::Video, StepState::Done, Some(rel), None).unwrap();

        let spec = FinishSpec { trim: Some((1.0, 4.0)), fade_out: 0.5, loudness: Some(-16.0), ..Default::default() };
        let (a, rel) = finish(&lib, &a.id, 0, &spec, &CancellationToken::new()).await.unwrap();
        assert_eq!(rel, PathBuf::from("video-2.mp4"));
        assert_eq!(a.current(Step::Video), Some(rel.as_path()));
        let out = lib.abs(&a, &rel);
        assert!(poster_of(&out).is_file(), "a poster");
        let rec = Record::read(&out).unwrap();
        assert_eq!((rec.settings["tool"].as_str(), rec.settings["from"].as_str()), (Some("finish"), Some("v1")));
        assert_eq!(rec.settings["prompt"], "integrated_multimodal_description: a test", "the words travel on");
        assert!(rec.licences.iter().any(|l| l.component.contains("MiniMax")), "the model's licence travels on");
        assert!((rec.settings["seconds"].as_f64().unwrap() - 3.0).abs() < 0.15);
        let wav = dir.path().join("s.wav");
        save(&lib, &a.id, 1, &wav, None, &CancellationToken::new()).await.unwrap();
        assert!(wav.is_file());
        let sheet = dir.path().join("sheet.png");
        save(&lib, &a.id, 1, &sheet, Some(12), &CancellationToken::new()).await.unwrap();
        assert!(sheet.is_file());
    }

    /// A phone's clip (30 fps, stored sideways) brought in, then finished: never called AI-generated.
    #[tokio::test]
    async fn a_persons_own_clip_comes_in() {
        if !ffmpeg::available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let cancel = CancellationToken::new();
        let (flat, phone) = (dir.path().join("flat.mp4"), dir.path().join("my phone.mov"));
        let make = |args: &[&str], out: &Path| {
            let inv =
                artlab_engines::process::Invocation::new(ffmpeg::program("ffmpeg")).args(["-hide_banner", "-loglevel", "error", "-y"]);
            ffmpeg::run_now(&inv.args(args.iter().copied()).arg(out)).unwrap();
        };
        make(&["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p"], &flat);
        make(&["-display_rotation", "90", "-i", flat.to_str().unwrap(), "-c", "copy"], &phone);
        assert!(importable(&phone).is_ok());
        std::fs::write(dir.path().join("note.mp4"), b"not a video").unwrap();
        assert!(importable(&dir.path().join("note.mp4")).is_err());

        let a = lib.create(artlab_core::Have::Idea, Want::Video, "my phone", "", 0, vec![Step::Video]).unwrap();
        let out = lib.abs(&a, &import(&lib, &a.id, &phone, &cancel).await.unwrap());
        let p = ffmpeg::probe(&out).unwrap();
        assert_eq!((p.width, p.height, p.fps.round() as u32, p.has_sound), (180, 320, 24, false), "upright, H3's frame rate");
        assert!((p.seconds - 3.0).abs() < 0.1 && poster_of(&out).is_file());
        assert!(ffmpeg::as_kept(&ffmpeg::probe_json(&out).unwrap()), "what import makes needs no second conversion");
        let rec = Record::read(&out).unwrap().settings;
        assert_eq!((rec["tool"].as_str(), rec["ai_generated"].as_bool()), (Some("import"), Some(false)));

        let spec = FinishSpec { trim: Some((0.5, 2.5)), ..Default::default() };
        let (a, rel) = finish(&lib, &a.id, 0, &spec, &cancel).await.unwrap();
        let done = lib.abs(&a, &rel);
        assert_eq!(Record::read(&done).unwrap().settings["ai_generated"].as_bool(), Some(false));
        let says = ffmpeg::comment(&ffmpeg::probe_json(&done).unwrap()).unwrap_or_default();
        assert!(!says.contains("AI-generated"), "{says}");
    }
}
