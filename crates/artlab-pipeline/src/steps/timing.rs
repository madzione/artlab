//! What each run is for the history of run times (docs/studio-ui.md#run-times): the runner writes it down with the seconds a run took, and
//! the forms ask the history with the same description, so both have to come from here. Only what decides the time goes
//! in (model, engine, steps, sizes, parts switched on), never words, seeds or the person's files.
//!
//! The seconds in here are artlab's first guesses, measured on the RX 9070; they carry times between sizes and steps.

use std::path::Path;

use artlab_core::Settings;
use artlab_core::moves::{self, MoveEngine};
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::Record;
use artlab_core::settings::{FastWay, ModelEngine, RefineEngine, SetModel, ThinkingBudget, ThinkingEffort};
use artlab_core::timings::{Run, Work};
use artlab_core::{Asset, Library};
use artlab_engines::catalog::{BEN3, REALESRGAN, Resolved, SAM3, SD_VULKAN, WTIVO_ENGINE};
use artlab_engines::{audiocpp, bs_roformer, qwen3_tts, soulx_singer, ultratex, video as h3};
use artlab_geo::studio::{self, SIZE_STEP};

use super::extract::{ExtractJob, FindJob, Look};
use super::image_studio::{self, ImageJob, ImageTool, Transparency};
use super::music::MusicJob;
use super::separate::SeparateJob;
use super::styles::{DEFAULT_REF_SIZE, StyleAddRefJob, StyleCreateJob};
use super::video::{VideoJob, VideoTool};
use super::voice::{VoiceConvertJob, VoiceDesignJob};
use super::words::{WordsJob, WordsTask};
use super::{Editor, MoveJob, SkinJob, SkinStage, d3v3_model, refine, texture};
use crate::{FrontChoice, RigFrom, RunOptions, ViewTweaks};

/// A file's name without its folder.
fn name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Which build of an engine runs: its folder under artlab's engines ("sd-e368242-t3"), else the program's name
/// and the day it was built (a system package that was updated is another engine).
fn engine(s: &Settings, bin: &Path) -> String {
    if let Ok(rel) = bin.strip_prefix(&s.engines_dir)
        && let Some(dir) = rel.components().next()
    {
        return dir.as_os_str().to_string_lossy().into_owned();
    }
    match built(bin) {
        Some(day) => format!("{} {}", name(bin), day.format("%Y-%m-%d")),
        None => name(bin),
    }
}

fn built(bin: &Path) -> Option<chrono::DateTime<chrono::Local>> {
    Some(std::fs::metadata(bin).ok()?.modified().ok()?.into())
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

// ----------------------------------------------------------------------------------------------- image

/// What decides an Image run's time, from a job or from a record.
struct ImageFacts {
    tool: &'static str,
    engine: String,
    model: String,
    steps: u32,
    /// Guidance above 1 draws every step twice.
    guided: bool,
    width: u32,
    height: u32,
    batch: u32,
    /// Pictures the model reads.
    refs: u32,
    loras: usize,
    /// How much may change, when the run starts from a picture: only that share of the steps runs.
    strength: Option<f32>,
    transparent: String,
}

impl ImageFacts {
    fn work(self) -> Work {
        let mp = self.width as f64 * self.height as f64 / (1024.0 * 1024.0);
        // docs/image-studio.md#engine: 5.1 s a step at 1 MP, 3.1 s without guidance, and 1.1 / 1.7 s for each picture read.
        let (draw, read) = if self.guided { (5.1, 1.1) } else { (3.1, 1.7) };
        let steps = self.steps as f64 * self.strength.unwrap_or(1.0) as f64;
        let one = steps * (draw * mp.powf(1.38) + read * self.refs as f64) + if self.strength.is_some() { 12.0 * mp } else { 0.0 };
        let mut w = Work::new(&format!("image {}", self.tool), self.model, 8.0 + one * self.batch.max(1) as f64)
            .with("engine", self.engine)
            .with("steps", self.steps)
            .with("guidance", on_off(self.guided))
            .with("pictures", self.refs)
            .with("loras", self.loras)
            .size(format!("{}×{} ×{}", self.width, self.height, self.batch.max(1)));
        if let Some(k) = self.strength {
            w = w.with("strength", format!("{k:.2}"));
        }
        if self.transparent != "None" {
            w = w.with("transparent", self.transparent);
        }
        w
    }
}

/// The size of a picture's file, or 1024² while there is none.
fn picture_size(p: Option<&Path>) -> (u32, u32) {
    p.and_then(|p| artlab_geo::picture::dimensions(p).ok()).unwrap_or((1024, 1024))
}

pub fn image(s: &Settings, r: &Resolved, job: &ImageJob) -> Work {
    let (w, h) = picture_size(job.source.as_deref());
    match job.tool {
        ImageTool::Upscale => return upscale(s, r, job.scale, (w, h)),
        ImageTool::CutOut => return cutout(s, r, false),
        _ => {}
    }
    let r = &r.with_set(SetModel::QwenImage, job.set.as_deref());
    let recipe = r.recipe(SetModel::QwenImage);
    let turbo = job.turbo && matches!(recipe.fast.way, Some(FastWay::Turbo) | None);
    let model = if turbo { r.qwen_turbo() } else { r.qwen_image().ok().map(|q| q.diffusion) };
    let draw = if job.turbo { &recipe.fast.draw } else { &recipe.standard };
    let own_sigmas = draw.sigmas.as_ref().filter(|s| s.len() > 1).map(|s| s.len() as u32 - 1);
    let steps = own_sigmas.unwrap_or(if job.turbo { draw.steps.unwrap_or(image_studio::TURBO_STEPS) } else { job.steps });
    let guidance = if job.turbo { draw.guidance.unwrap_or(image_studio::TURBO_CFG) } else { job.cfg_scale };
    let work_size = studio::working_size(w, h, image_studio::WORK_PIXELS);
    let asked = (job.width > 0 && job.height > 0).then_some((job.width, job.height));
    let (width, height) = match job.tool {
        ImageTool::Generate => {
            let (w, h) = asked.unwrap_or_else(|| {
                job.sketch.as_deref().map_or((1024, 1024), |p| {
                    let (sw, sh) = picture_size(Some(p));
                    studio::working_size(sw, sh, image_studio::WORK_PIXELS)
                })
            });
            image_studio::fit_pixels(w, h)
        }
        ImageTool::Compose => {
            let (w, h) = asked.unwrap_or_else(|| {
                let (w, h) = picture_size(job.references.first().map(|p| p.as_path()));
                studio::working_size(w, h, image_studio::WORK_PIXELS)
            });
            image_studio::fit_pixels(w, h)
        }
        ImageTool::Extend => {
            let m = job.margins;
            let up = |v: u32| v.div_ceil(SIZE_STEP) * SIZE_STEP;
            (up(w + m.left + m.right), up(h + m.top + m.bottom))
        }
        ImageTool::Redraw => image_studio::fit_pixels(w * job.scale.max(1), h * job.scale.max(1)),
        _ => work_size,
    };
    ImageFacts {
        tool: job.tool.key(),
        engine: engine(s, &r.sd_server),
        model: model.as_deref().map(name).unwrap_or_default(),
        steps,
        guided: guidance > 1.0,
        width,
        height,
        batch: if job.tool == ImageTool::Generate { job.batch.clamp(1, 8) } else { 1 },
        refs: match job.tool {
            ImageTool::Generate => u32::from(job.sketch.is_some()) + job.style_refs.len() as u32,
            ImageTool::Redraw => 0,
            ImageTool::Edit => 1 + job.references.len() as u32 + job.style_refs.len() as u32,
            ImageTool::Compose => job.references.len() as u32 + job.style_refs.len() as u32,
            _ => 1,
        },
        loras: job.loras.len() + usize::from(job.turbo && matches!(recipe.fast.way, Some(FastWay::Lora { .. }))),
        strength: matches!(job.tool, ImageTool::Inpaint | ImageTool::Redraw).then_some(job.strength),
        transparent: match job.transparent {
            Transparency::None => "None".into(),
            t => format!("{t:?}"),
        },
    }
    .work()
}

/// Art style reference image generation (1..=4 reference images drawn with Qwen-Image 2.1).
pub fn style_create(s: &Settings, r: &Resolved, job: &StyleCreateJob) -> Work {
    let count = job.subjects.len().clamp(1, artlab_core::styles::MAX_REFS) as u32;
    style_ref_work(s, r, job.set.as_deref(), job.turbo, job.width, job.height, job.steps, job.cfg_scale, job.loras.len(), count)
}

/// Generating one additional (or replacement) art style reference image with Qwen-Image 2.1.
pub fn style_add_ref(s: &Settings, r: &Resolved, job: &StyleAddRefJob) -> Work {
    style_ref_work(s, r, job.set.as_deref(), job.turbo, job.width, job.height, job.steps, job.cfg_scale, job.loras.len(), 1)
}

#[allow(clippy::too_many_arguments)]
fn style_ref_work(
    s: &Settings,
    r: &Resolved,
    set: Option<&str>,
    turbo_on: bool,
    width: u32,
    height: u32,
    steps: u32,
    cfg_scale: f32,
    loras: usize,
    count: u32,
) -> Work {
    let r = &r.with_set(SetModel::QwenImage, set);
    let recipe = r.recipe(SetModel::QwenImage);
    let turbo = turbo_on && matches!(recipe.fast.way, Some(FastWay::Turbo) | None);
    let model = if turbo { r.qwen_turbo() } else { r.qwen_image().ok().map(|q| q.diffusion) };
    let draw = if turbo_on { &recipe.fast.draw } else { &recipe.standard };
    let own_sigmas = draw.sigmas.as_ref().filter(|s| s.len() > 1).map(|s| s.len() as u32 - 1);
    let steps = own_sigmas.unwrap_or(if turbo_on { draw.steps.unwrap_or(image_studio::TURBO_STEPS) } else { steps });
    let guidance = if turbo_on { draw.guidance.unwrap_or(image_studio::TURBO_CFG) } else { cfg_scale };
    let (w, h) = if width == 0 || height == 0 { (DEFAULT_REF_SIZE, DEFAULT_REF_SIZE) } else { (width, height) };
    let (w, h) = image_studio::fit_pixels(w, h);
    ImageFacts {
        tool: "style-ref",
        engine: engine(s, &r.sd_server),
        model: model.as_deref().map(name).unwrap_or_default(),
        steps,
        guided: guidance > 1.0,
        width: w,
        height: h,
        batch: count.max(1),
        refs: 0,
        loras: loras + usize::from(turbo_on && matches!(recipe.fast.way, Some(FastWay::Lora { .. }))),
        strength: None,
        transparent: "None".into(),
    }
    .work()
}

/// Real-ESRGAN, from the Image studio or a 3D asset's picture.
fn upscale(s: &Settings, r: &Resolved, factor: u32, (w, h): (u32, u32)) -> Work {
    // ~15 s at 1 MP (the engine always enlarges four times; ×2 is halved after).
    let mp = w as f64 * h as f64 / (1024.0 * 1024.0);
    Work::new("upscale picture", REALESRGAN.files[0].name, 3.0 + 12.0 * mp + if factor == 4 { 4.0 * mp } else { 0.0 })
        .with("engine", engine(s, &r.sd_cli))
        .with("factor", factor)
        .size(format!("{w}×{h}"))
}

fn cutout(s: &Settings, r: &Resolved, whole: bool) -> Work {
    let w = Work::new("cut-out", BEN3.id, if whole { 1.0 } else { 2.0 }).with("engine", engine(s, &r.trellis_cli));
    if whole { w.with("whole picture", "on") } else { w }
}

/// Extract: looking for things.
pub fn find(s: &Settings, r: &Resolved, job: &FindJob) -> Work {
    let everything = job.look == Look::Everything;
    let helper = r.recipe(SetModel::Helper).helper;
    let thinking = everything && helper.thinking.unwrap_or(false);
    let mut guess = if everything { 11.0 } else { 3.0 };
    if thinking {
        guess += helper_thinking_extra(&helper);
    }
    let w = Work::new("find things", SAM3.id, guess).with("engine", engine(s, &r.sam3)).with("everything", on_off(everything));
    if !everything {
        return w;
    }
    let w = w.with("helper", r.helper(None).map(|h| name(&h.model)).unwrap_or_default());
    if thinking { with_helper_thinking(w, &helper) } else { w }
}

/// Extra seconds for a prompt helper run with thinking enabled, before historical timings exist.
fn helper_thinking_extra(h: &artlab_core::settings::HelperRecipe) -> f64 {
    match h.thinking_budget {
        Some(ThinkingBudget::Unlimited) => 45.0,
        Some(ThinkingBudget::Tokens(0)) => 0.0,
        Some(ThinkingBudget::Tokens(n)) => (n as f64 / 120.0).clamp(6.0, 60.0),
        None => 20.0,
    }
}

fn with_helper_thinking(mut w: Work, h: &artlab_core::settings::HelperRecipe) -> Work {
    w = w.with("thinking", "on");
    if let Some(effort) = h.effort.filter(|&e| e != ThinkingEffort::Auto) {
        w = w.with("effort", effort.label().to_lowercase());
    }
    if let Some(b) = h.thinking_budget {
        w = w.with(
            "budget",
            match b {
                ThinkingBudget::Unlimited => "unlimited".to_string(),
                ThinkingBudget::Tokens(n) => n.to_string(),
            },
        );
    }
    w
}

/// Extract: the pictures, and what Qwen-Image draws for them.
pub fn extract(s: &Settings, r: &Resolved, job: &ExtractJob) -> Work {
    let n = job.things.len().max(1);
    let edit = if job.turbo { 13.0 } else { 38.0 };
    let edits = if job.complete { n } else { 0 } + usize::from(job.background);
    let w = Work::new("extract", BEN3.id, 1.5 * n as f64 + edit * edits as f64)
        .with("engine", engine(s, &r.trellis_cli))
        .with("complete", on_off(job.complete))
        .with("background", on_off(job.background))
        .size(format!("{n} things"));
    if !job.draws() {
        return w;
    }
    let r = &r.with_set(SetModel::QwenImage, job.set.as_deref());
    let recipe = r.recipe(SetModel::QwenImage);
    let turbo = job.turbo && matches!(recipe.fast.way, Some(FastWay::Turbo) | None);
    let model = if turbo { r.qwen_turbo() } else { r.qwen_image().ok().map(|q| q.diffusion) };
    let fast_way = if !job.turbo {
        "off"
    } else {
        match &recipe.fast.way {
            Some(FastWay::Turbo) | None => "turbo",
            Some(FastWay::Lora { .. }) => "lora",
            Some(FastWay::BuiltIn) => "built-in",
        }
    };
    w.with("drawn by", model.as_deref().map(name).unwrap_or_default()).with("fast", fast_way)
}

// ----------------------------------------------------------------------------------------------- video

/// `source`: the clip Extend, Edit and Upscale start from, as width, height and frames.
pub fn video(s: &Settings, r: &Resolved, job: &VideoJob, source: Option<(u32, u32, u32)>) -> Work {
    let r = &r.with_set(SetModel::H3, job.set.as_deref());
    let flash = job.fast && r.h3_fast_is_flash();
    let steps = super::video::schedule(r, job).0;
    let (sw, sh, sf) = source.unwrap_or((864, 480, 124));
    let transformer = |references: bool, fast: bool| r.h3(references, fast).map(|f| name(&f.transformer)).unwrap_or_default();
    let kind = format!("video {}", job.tool.label().to_lowercase());
    let drawn = |refs: bool, guess: f64| {
        Work::new(&kind, transformer(refs, job.fast), guess)
            .with("engine", engine(s, &r.sd_cli))
            .with("fast", on_off(job.fast))
            .with("steps", steps)
            .with("loras", job.loras.len())
    };
    let size = |w: u32, h: u32, f: u32| format!("{w}×{h} × {f}");
    match job.tool {
        VideoTool::Generate | VideoTool::References => {
            let ((w, h), frames) = (job.size(), h3::frames_for(job.seconds));
            let second = job.upscale.then(|| h3::size_for(&format!("{w}:{h}"), 768.max(job.short)));
            let pictures = job.pictures.len() + job.start.is_some() as usize + job.end.is_some() as usize;
            drawn(job.tool == VideoTool::References, h3::estimate_seconds(w, h, frames, steps, flash, second))
                .with("second pass", on_off(job.upscale))
                .with("pictures", pictures)
                .with("clips", job.videos.len())
                .with("sounds", job.sounds.len())
                .size(size(w, h, frames))
        }
        VideoTool::Extend => {
            let (w, h) = h3::extend_size(sw, sh);
            let frames = h3::frames_for(job.seconds + h3::seconds_of(1));
            drawn(false, h3::estimate_seconds(w, h, frames, steps, flash, None)).size(size(w, h, frames))
        }
        VideoTool::Edit => {
            let pictures = job.pictures.len() as u32;
            let (w, h) = h3::edit_size(sw, sh, sf, pictures, job.short).drawn;
            let frames = h3::edit_frames(sf);
            drawn(true, h3::edit_estimate_seconds(w, h, frames, pictures, steps, job.fast))
                .with("pictures", pictures)
                .size(size(w, h, frames))
        }
        VideoTool::Upscale => {
            let short = sw.min(sh).max(1);
            let from = size(sw, sh, sf);
            if job.quick {
                let to = job.to.or((short >= h3::REGEN_FROM).then_some(1440));
                let (tw, th) = h3::quick_size(sw, sh, to);
                let model = r.relayvsr().map(|(dit, _)| name(&dit)).unwrap_or_default();
                return Work::new("video quick upscale", model, h3::quick_estimate_seconds(sw, sh, sf))
                    .with("engine", engine(s, &r.sd_cli))
                    .size(format!("{from} → {tw}×{th}"));
            }
            let (tw, th, steps, how) = match job.to {
                Some(to) => {
                    let (w, h) = h3::scaled_size(sw, sh, to as f32 / short as f32);
                    let sigmas = if job.redraw { h3::REGEN_REDRAW.len() } else { h3::REGEN_KEEP.len() };
                    (w, h, sigmas as u32 - 1, if job.redraw { "redraw" } else { "keep" })
                }
                None => {
                    let (w, h) = h3::scaled_size(sw, sh, job.scale.clamp(1.2, 2.0));
                    (w, h, 4, if job.fast { "factor, fast" } else { "factor" })
                }
            };
            let mut w = Work::new(&kind, transformer(false, false), h3::upscale_estimate_seconds(sw, sh, tw, th, sf, steps))
                .with("engine", engine(s, &r.sd_cli))
                .with("way", how)
                .with("steps", steps)
                .size(format!("{from} → {tw}×{th}"));
            if job.to.is_none() {
                w = w.with("loras", job.loras.len());
            }
            w
        }
    }
}

// ----------------------------------------------------------------------------------------------- music, the helper

fn music_work(engine: String, model: String, sampler: String, depth: u64, score: bool, steps: u32, seconds: f64) -> Work {
    Work::new("music", model, audiocpp::estimate_seconds(seconds as f32, steps))
        .with("engine", engine)
        .with("steps", steps)
        .with("sampler", sampler)
        .with("depth", depth)
        .with("score", on_off(score))
        .size(format!("{seconds:.0} s"))
}

pub fn music(s: &Settings, r: &Resolved, job: &MusicJob) -> Work {
    let r = &r.with_set(SetModel::AceMusic, job.set.as_deref());
    let model = r.ace_music().map(|p| name(&p)).unwrap_or_default();
    music_work(engine(s, &r.audiocpp), model, job.sampler.id().into(), job.loop_depth as u64, job.score, job.steps, job.seconds as f64)
}

pub fn separate(s: &Settings, r: &Resolved, job: &SeparateJob) -> Work {
    let model = r.bs_roformer_sw().map(|p| name(&p)).unwrap_or_default();
    let secs = if job.seconds > 0.0 { job.seconds } else { artlab_core::sound::seconds_of(&job.source).unwrap_or(60.0) };
    Work::new("music separate", model, bs_roformer::estimate_seconds(secs, job.overlap))
        .with("engine", engine(s, &r.audiocpp))
        .with("overlap", job.overlap)
        .size(format!("{secs:.0} s"))
}

pub fn voice_design(s: &Settings, r: &Resolved, job: &VoiceDesignJob) -> Work {
    let model = r.qwen3_tts_voicedesign().map(|p| name(&p)).unwrap_or_default();
    let chars = job.text.trim().chars().count().max(20);
    let bucket = ((chars + 25) / 50 * 50).max(50);
    Work::new("voice design", model, qwen3_tts::estimate_seconds(chars))
        .with("engine", engine(s, &r.audiocpp))
        .size(format!("{bucket} chars"))
}

pub fn voice_convert(s: &Settings, r: &Resolved, job: &VoiceConvertJob) -> Work {
    let model = r.soulx_singer_svc().map(|p| name(&p)).unwrap_or_default();
    let secs = if job.seconds > 0.0 { job.seconds } else { artlab_core::sound::seconds_of(&job.vocals).unwrap_or(60.0) };
    Work::new("voice convert", model, soulx_singer::estimate_seconds(secs, job.steps))
        .with("engine", engine(s, &r.audiocpp))
        .with("steps", job.steps)
        .with("guidance", on_off(job.guidance > 0.0))
        .size(format!("{secs:.0} s"))
}

pub fn words(s: &Settings, r: &Resolved, job: &WordsJob) -> Work {
    let mut guess = match job.task {
        WordsTask::MusicWords | WordsTask::DescribeSong | WordsTask::Blend | WordsTask::Cover | WordsTask::TrackList => 10.0,
        WordsTask::Improve | WordsTask::Describe | WordsTask::DescribeStyle | WordsTask::DescribeVideo | WordsTask::Change(_) => 15.0,
        WordsTask::ChangeSeen(_) => 15.0,
        WordsTask::Lyrics | WordsTask::ShortenLyrics | WordsTask::ExtendLyrics | WordsTask::VideoWords => 20.0,
        WordsTask::ImproveEdit | WordsTask::VideoEditWords => 25.0,
    };
    let song = job.task == WordsTask::DescribeSong;
    let helper = r.recipe(SetModel::Helper).helper;
    let thinking = !song && helper.thinking.unwrap_or(false);
    if thinking {
        guess += helper_thinking_extra(&helper);
    }
    let (model, server) = if song { (r.captioner(), &r.llama_music) } else { (r.helper(None), &r.llama_server) };
    let model = model.map(|h| name(&h.model)).unwrap_or_default();
    let mut w = Work::new("prompt helper", model, guess).with("engine", engine(s, server)).with("task", format!("{:?}", job.task));
    if thinking {
        w = with_helper_thinking(w, &helper);
    }
    // The forms ask before the pictures are read: how many there were only tells runs of a task apart.
    if job.pictures.is_empty() { w } else { w.size(format!("{} pictures", job.pictures.len())) }
}

// ----------------------------------------------------------------------------------------------- 3D

/// The asset a 3D step runs on, as far as its time goes; for an asset that isn't there yet, what it will be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Subject {
    pub want: Want,
    /// It has a back and sides (the Model step builds from four views).
    pub views: bool,
    /// Its current model's own 3D detail (Refine without a grid of its own).
    pub grid: Option<u32>,
    /// Its picture's size (Upscale).
    pub picture: Option<(u32, u32)>,
    /// What its current rig was made from (Animate).
    pub rig_from: Option<RigFrom>,
}

impl Subject {
    pub fn new(want: Want, views: bool) -> Self {
        Self { want, views, grid: None, picture: None, rig_from: None }
    }

    pub fn of(lib: &Library, a: &Asset, opts: &RunOptions) -> Self {
        let mut on = Self::new(a.want, a.current(Step::Back).is_some_and(|p| lib.abs(a, p).is_file()));
        if opts.refine && opts.res.unwrap_or(0) == 0 {
            on.grid = a.current(Step::Model).and_then(|p| super::ModelDetail::of(&lib.abs(a, p))).map(|d| d.grid());
        }
        if opts.upscale.is_some() {
            on.picture = a.current(Step::Picture).map(|p| picture_size(Some(&lib.abs(a, p))));
        }
        on.rig_from = a.current(Step::Rig).and_then(|p| super::RigReport::beside(&lib.abs(a, p))).map(|r| r.from);
        on
    }
}

/// What Refine detail takes at `grid` (docs/model-and-refine.md#refine-detail): Hi3D, or Direct3D-V3's cascade with its normal map.
fn refine_guess(engine: RefineEngine, grid: u32) -> f64 {
    match (engine, grid) {
        (RefineEngine::Hi3d, 0..=512) => 60.0,
        (RefineEngine::Hi3d, 513..=1024) => 600.0,
        (RefineEngine::Hi3d, _) => 1500.0,
        (RefineEngine::D3v3, 0..=512) => 160.0,
        (RefineEngine::D3v3, 513..=1024) => 500.0,
        (RefineEngine::D3v3, _) => 1500.0,
    }
}

/// What a VecShape build takes with its parts (docs/model-and-refine.md#time).
fn vecshape_guess(res: u32, detail: bool, paint: bool) -> f64 {
    let detail = match (detail, res >= 1536) {
        (false, _) => 0.0,
        (true, false) => 650.0,
        (true, true) => 2550.0,
    };
    200.0 + detail + if paint { 950.0 } else { 0.0 }
}

/// Which model edits or draws pictures for the 3D steps: its file, its steps and whether it is Qwen-Image 2.1.
fn editor(e: anyhow::Result<Editor>) -> (String, u32, bool, (u32, u32)) {
    match e {
        Ok(e) => (e.models().first().map(|m| name(Path::new(&m.file))).unwrap_or_default(), e.steps, e.is_qwen(), (e.width, e.height)),
        // Not installed: the run would stop at once.
        Err(_) => (String::new(), 0, true, (1024, 1024)),
    }
}

/// One step of a 3D asset (or its picture) with a run's options.
pub fn step(s: &Settings, r: &Resolved, lib: &Library, step: Step, on: Subject, opts: &RunOptions) -> Work {
    let want = format!("{:?}", on.want).to_lowercase();
    match step {
        Step::Picture => picture(s, r, on, opts),
        Step::Cutout => cutout(s, r, opts.whole_picture),
        Step::Back => views(s, r, on, opts),
        Step::Model => model(s, r, on, opts).with("subject", want),
        Step::Split => Work::new("split", "", 10.0),
        Step::Finished => {
            let faces = opts.finish_faces.unwrap_or(s.finish.faces);
            Work::new("quick finish", "", 90.0)
                .with("engine", engine(s, &r.post_replay))
                .with("atlas", opts.finish_atlas.unwrap_or(s.finish.atlas))
                .with("subject", want)
                .size(format!("{faces} faces"))
        }
        Step::GameReady => {
            use artlab_core::gameready::{Kind, Remesher};
            let sheet = on.want == Want::Props;
            let saved = || if sheet { super::sheet_options(s) } else { s.game_ready.options(Kind::of(on.want)) };
            let o = opts.game.clone().unwrap_or_else(saved).sane();
            let bin = if o.remesher == Remesher::Lato2 { &r.lato2 } else { &r.autoremesher };
            Work::new("game-ready", o.remesher.label(), if sheet { 150.0 } else { 40.0 })
                .with("engine", engine(s, bin))
                .with("subject", want)
                .with("voxel", o.voxel)
                .with("retries", o.retries)
                .with("texture", o.texture)
                .with("maps", on_off(o.surface_maps))
                .with("lods", on_off(o.lods))
                .with("pixel match", on_off(o.pixel_match))
                .size(format!("{} triangles", o.triangles))
        }
        Step::Rig => {
            let full = opts.rig_from == RigFrom::Model;
            Work::new("rig", "skintokens", if full { 45.0 } else { 32.0 })
                .with("engine", engine(s, &r.skintokens))
                .with("from", opts.rig_from.label())
                .with("any shape", on_off(opts.any_shape))
        }
        Step::Animate => {
            let ids = opts.moves.clone().unwrap_or_else(|| moves::DEFAULT_MOVES.iter().map(|m| m.to_string()).collect());
            // Preset and Kimodo clips are played at once; UniMate makes its moves on the rig, ~10 s each (docs/rig-and-moves.md#any-shape).
            let own = if ids.iter().all(|i| moves::DEFAULT_MOVES.contains(&i.as_str())) { vec![] } else { moves::own_moves(lib.root()) };
            let made = own.iter().filter(|m| m.engine == MoveEngine::Unimate && ids.contains(&m.id)).count();
            let from = on.rig_from.unwrap_or(opts.rig_from);
            let play = if from == RigFrom::Model { 18.0 } else { 7.0 };
            Work::new("moves", "", play + ids.len() as f64 * 0.2 + 10.0 * made as f64)
                .with("from", from.label())
                .with("unimate", on_off(made > 0))
                .size(format!("{} moves, {made} made", ids.len()))
        }
        // The Music and Video studios have jobs of their own.
        Step::Music => Work::new("music", "", 60.0),
        Step::Video => Work::new("video generate", "", 180.0),
    }
}

fn picture(s: &Settings, r: &Resolved, on: Subject, opts: &RunOptions) -> Work {
    if let Some(f) = opts.upscale {
        return upscale(s, r, f, on.picture.unwrap_or((1024, 1024)));
    }
    if let Some(b) = &opts.brush {
        return brush(s, r, b.whole);
    }
    let (model, steps, qwen, (w, h)) = editor(Editor::picture(r, s, opts.picture_model, on.want == Want::Picture));
    let t = opts.picture.clone().unwrap_or_default();
    let steps = t.steps.unwrap_or(steps);
    let (w, h) = (t.width.unwrap_or(w), t.height.unwrap_or(h));
    let mp = w as f64 * h as f64 / (1024.0 * 1024.0);
    // sd-cli loads the model for every picture: ~14 s for Qwen-Image 2.1, ~7 s for FLUX.2 klein.
    let guess = if qwen { 14.0 + 4.8 * steps as f64 * mp.powf(1.38) } else { 7.0 + 1.5 * steps as f64 * mp };
    let guided = t.cfg_scale.unwrap_or(if qwen { 4.0 } else { 1.0 }) > 1.0;
    Work::new("picture", model, guess)
        .with("engine", engine(s, &r.sd_cli))
        .with("steps", steps)
        .with("guidance", on_off(guided))
        .size(format!("{w}×{h}"))
}

/// Image · edit: a painted area or the whole picture.
fn brush(s: &Settings, r: &Resolved, whole: bool) -> Work {
    let (model, steps, qwen, _) = editor(Editor::new(r, s));
    Work::new("picture edit", model, if qwen { 75.0 } else { 15.0 })
        .with("engine", engine(s, &r.sd_cli))
        .with("steps", steps)
        .with("whole", on_off(whole))
}

fn views(s: &Settings, r: &Resolved, on: Subject, opts: &RunOptions) -> Work {
    if let Some(b) = &opts.brush {
        return brush(s, r, b.whole);
    }
    let (model, steps, qwen, _) = editor(Editor::new(r, s));
    let ViewTweaks { tries, keep_facing, .. } = opts.views.clone().unwrap_or_default();
    let all = if qwen { 600.0 } else { 70.0 };
    let (what, share) = match (&opts.own_view, opts.side, opts.front) {
        (Some(_), ..) => ("own picture", 0.05),
        (_, Some(_), _) => ("one side", 0.3),
        (.., Some(FrontChoice::Mine)) => ("own front", 0.8),
        (.., Some(FrontChoice::Drawn)) if opts.seed.is_none() => ("drawn front", 0.8),
        _ => ("all", 1.0),
    };
    Work::new("views", model, all * share)
        .with("engine", engine(s, &r.sd_cli))
        .with("steps", steps)
        .with("draws", what)
        .with("tries", tries)
        .with("keep facing", on_off(keep_facing))
        .with("subject", if on.want == Want::Character { "character" } else { "prop" })
}

fn model(s: &Settings, r: &Resolved, on: Subject, opts: &RunOptions) -> Work {
    if opts.hero {
        let res = opts.res.unwrap_or(1024);
        let guess = if res >= 1400 { 1800.0 } else { 780.0 };
        return Work::new("hero face", "pixal3d", guess).with("engine", engine(s, &r.trellis_cli)).with("detail", res);
    }
    if opts.refine {
        let e = opts.refine_engine.unwrap_or_else(|| refine::engine_or_fallback(r, s.model.refine_engine));
        let grid = opts.res.filter(|v| *v > 0).unwrap_or_else(|| artlab_engines::hi3d::grid_for(on.grid.unwrap_or(1024)));
        let bin = if e == RefineEngine::Hi3d { &r.hi3d } else { &r.d3v3 };
        return Work::new("refine", e.id(), refine_guess(e, grid))
            .with("engine", engine(s, bin))
            .with("grid", grid)
            .with("faces", opts.refine_faces.unwrap_or(1_000_000));
    }
    if opts.texture {
        let px = texture::view_size(opts.res).unwrap_or(ultratex::VIEW_PX);
        let guess = match px {
            0..=512 => 420.0,
            513..=1024 => 600.0,
            _ => 2700.0,
        };
        return Work::new("retexture", "ultratex", guess).with("engine", engine(s, &r.sd_ultratex)).with("view", px);
    }
    let res = opts.res.unwrap_or(s.model.res);
    let views = on.views && !opts.single_view;
    if super::builds_with_vecshape(r, s, opts, on.want, views) {
        let parts = d3v3_model::Parts::of(s, opts);
        // Without the fine detail the shape is VecShape's own, whatever detail is picked; with it, res buckets to the
        // stage Direct3D-V3 actually runs (1024 or 1536).
        let grid = if parts.detail { d3v3_model::stage_for(res) } else { 512 };
        let bin = if parts.detail { &r.d3v3 } else { &r.vecshape };
        return Work::new("build", ModelEngine::D3v3.id(), vecshape_guess(grid, parts.detail, parts.paint))
            .with("engine", engine(s, bin))
            .with("detail", grid)
            .with("paint", on_off(parts.paint))
            .with("faces", opts.refine_faces.unwrap_or(1_000_000));
    }
    let (shape, texture) = (opts.shape_steps.unwrap_or(12), opts.texture_steps.unwrap_or(12));
    let base = match on.want {
        Want::Character => 120.0,
        Want::Props => 360.0,
        _ => 240.0,
    };
    // About half the build is the flows, a third of that the texture's.
    let flows = 0.5 + 0.5 * (0.67 * shape as f64 + 0.33 * texture as f64) / 12.0;
    let guess = base * if res >= 1400 { 2.8 } else { 1.0 } * flows + if views { 60.0 } else { 0.0 };
    let cleanup = opts.cleanup.unwrap_or_else(|| super::cleanup_or_fallback(r, s.model.cleanup));
    let watertight = cleanup == artlab_core::settings::Cleanup::Watertight;
    Work::new("build", ModelEngine::Pixal3d.id(), guess)
        .with("engine", engine(s, &r.trellis_cli))
        .with("detail", res)
        .with("views", if views { 4 } else { 1 })
        .with("shape steps", shape)
        .with("texture steps", texture)
        .with("atlas", opts.atlas.unwrap_or(2048))
        .with("clean-up", if watertight { WTIVO_ENGINE.id } else { "pixal3d" })
}

pub fn skin(s: &Settings, r: &Resolved, job: &SkinJob) -> Work {
    let (model, steps, qwen, _) = editor(Editor::new(r, s));
    let draw = if qwen { 75.0 } else { 15.0 };
    let (what, guess) = match job.stage {
        SkinStage::Draw => ("draw", draw),
        SkinStage::Build { .. } => ("build", 60.0),
        SkinStage::DrawAndBuild => ("draw and build", draw + 60.0),
    };
    Work::new("skin", model, guess).with("engine", engine(s, &r.sd_cli)).with("steps", steps).with("does", what)
}

pub fn new_move(s: &Settings, r: &Resolved, job: &MoveJob) -> Work {
    match job.engine {
        // Only written down; made when a rig plays it.
        MoveEngine::Unimate => Work::new("new move", "unimate", 1.0),
        MoveEngine::Kimodo => Work::new("new move", "kimodo", 4.0 + job.seconds as f64)
            .with("engine", engine(s, &r.kimodo))
            .size(format!("{:.1} s", job.seconds)),
    }
}

// ----------------------------------------------------------------------------------------------- runs before the history

/// The Image and Music studios' runs already in the Library, from their records: a history to start with. The other
/// steps' records lack a time or the engine's build.
pub fn from_library(s: &Settings, r: &Resolved, lib: &Library) -> Vec<Run> {
    let mut runs = Vec::new();
    let music_engine = engine(s, &r.audiocpp);
    let music_since = built(&r.audiocpp);
    for a in lib.list() {
        let step = match a.want {
            Want::Picture | Want::Record => Step::Picture,
            Want::Music => Step::Music,
            _ => continue,
        };
        for v in a.step(step).map(|r| r.versions.clone()).unwrap_or_default() {
            let Some(rec) = Record::read(&lib.abs(&a, &v)) else { continue };
            let model = rec.models.first().map(|m| name(Path::new(&m.file))).unwrap_or_default();
            let run = match step {
                Step::Music => {
                    // An engine built since is another one: these runs then only stand in until it has its own.
                    let e = if music_since.is_some_and(|t| t <= rec.created) { music_engine.clone() } else { "earlier".into() };
                    music_from(&rec, e, model)
                }
                _ => {
                    let same = rec.engine_version.as_deref() == Some(SD_VULKAN.version);
                    image_from(&rec, if same { engine(s, &r.sd_server) } else { "earlier".into() }, model)
                }
            };
            runs.extend(run.map(|(work, seconds)| Run { at: rec.created, work, seconds }));
        }
    }
    runs.sort_by_key(|r| r.at);
    runs
}

fn music_from(rec: &Record, engine: String, model: String) -> Option<(Work, f64)> {
    let v = &rec.settings;
    if v["tool"] != "generate" {
        return None;
    }
    let sampler = v["sampler"].as_str()?.to_string();
    let steps = v["steps"].as_u64()? as u32;
    let work = music_work(engine, model, sampler, v["loop_depth"].as_u64()?, v["score"].as_bool()?, steps, v["seconds_asked"].as_f64()?);
    Some((work, rec.seconds?))
}

fn image_from(rec: &Record, engine: String, model: String) -> Option<(Work, f64)> {
    let v = &rec.settings;
    // One run made a whole batch; its first picture stands for it.
    if !rec.engine.ends_with("sd-server") || v["batch_index"].as_u64()? != 0 {
        return None;
    }
    let all = v["seconds_for_all"].as_f64()?;
    let tool = ImageTool::from_key(v["tool"].as_str()?)?;
    let refs = match tool {
        ImageTool::Generate => v["references"].as_array().map_or(0, |a| a.len() as u32),
        ImageTool::Redraw => 0,
        ImageTool::Edit | ImageTool::Compose => v["references"].as_array()?.len() as u32,
        _ => 1,
    };
    let work = ImageFacts {
        tool: tool.key(),
        engine,
        model,
        steps: v["steps"].as_u64()? as u32,
        guided: v["cfg_scale"].as_f64()? > 1.0,
        width: v["drawn_width"].as_u64().or_else(|| v["width"].as_u64())? as u32,
        height: v["drawn_height"].as_u64().or_else(|| v["height"].as_u64())? as u32,
        batch: (all / rec.seconds?).round().max(1.0) as u32,
        refs,
        loras: v["loras"].as_array().map_or(0, |l| l.len()),
        strength: matches!(tool, ImageTool::Inpaint | ImageTool::Redraw).then(|| v["strength"].as_f64().unwrap_or(1.0) as f32),
        transparent: v["transparent"].as_str().unwrap_or("None").into(),
    }
    .work();
    Some((work, all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::provenance::FileRef;

    fn bare() -> (tempfile::TempDir, Settings, Resolved, Library) {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let s = Settings { library_dir: d.join("lib"), models_dir: d.join("models"), engines_dir: d.join("engines"), ..Default::default() };
        let r = Resolved::new(&s);
        let lib = Library::new(s.library_dir.clone());
        (dir, s, r, lib)
    }

    #[test]
    fn words_and_seeds_never_get_in() {
        let (_d, s, r, lib) = bare();
        let secret = "a secret sentence";
        let img = ImageJob {
            prompt: secret.into(),
            typed: secret.into(),
            negative: secret.into(),
            seed: Some(987_654_321),
            ..Default::default()
        };
        let vid =
            VideoJob { words: secret.into(), sound: secret.into(), music: secret.into(), seed: Some(987_654_321), ..Default::default() };
        let mus = MusicJob { words: secret.into(), lyrics: secret.into(), seed: Some(987_654_321), ..Default::default() };
        let sep = SeparateJob {
            source: secret.into(),
            source_asset: Some(secret.into()),
            source_name: secret.into(),
            source_version_index: Some(0),
            source_version: Some("v1".into()),
            stems: vec![bs_roformer::Stem::Vocals],
            instrumental: false,
            overlap: 4,
            seconds: 30.0,
        };
        let vdes =
            VoiceDesignJob { name: secret.into(), instruct: secret.into(), text: secret.into(), seed: 987_654_321, ..Default::default() };
        let vcon = VoiceConvertJob {
            source_asset: Some(secret.into()),
            source_name: secret.into(),
            source_version_index: Some(0),
            source_unit: Some("music-1".into()),
            vocals: secret.into(),
            accompaniment: vec![],
            voice_id: Some(secret.into()),
            voice_name: secret.into(),
            voice_ref: secret.into(),
            voice_text: secret.into(),
            mix_with_accompaniment: true,
            match_vocal_level: true,
            vocal_gain_db: 0.0,
            steps: 32,
            guidance: 3.0,
            pitch_shift: 0,
            auto_pitch_shift: false,
            seed: 987_654_321,
            seconds: 30.0,
        };
        let wrd = WordsJob { text: secret.into(), change: secret.into(), instruction: Some(secret.into()), ..Default::default() };
        let opts = RunOptions { seed: Some(987_654_321), names: Some(vec![secret.into()]), ..Default::default() };
        let on = Subject::new(Want::Prop, false);
        let thing =
            super::super::extract::Thing { name: secret.into(), mask: secret.into(), small: secret.into(), score: 1.0, area: [0; 4] };
        let fnd = FindJob { source: secret.into(), look: Look::Words(vec![secret.into()]) };
        let ext = ExtractJob { source: secret.into(), things: vec![thing], complete: true, seed: Some(987_654_321), ..Default::default() };
        let sc = StyleCreateJob {
            name: secret.into(),
            description: secret.into(),
            negative: secret.into(),
            notes: secret.into(),
            subjects: vec![secret.into(), secret.into()],
            seed: Some(987_654_321),
            ..Default::default()
        };
        let sa = StyleAddRefJob { style_id: secret.into(), subject: secret.into(), seed: Some(987_654_321), ..Default::default() };
        let mut all = vec![
            find(&s, &r, &fnd),
            extract(&s, &r, &ext),
            image(&s, &r, &img),
            style_create(&s, &r, &sc),
            style_add_ref(&s, &r, &sa),
            video(&s, &r, &vid, None),
            music(&s, &r, &mus),
            separate(&s, &r, &sep),
            voice_design(&s, &r, &vdes),
            voice_convert(&s, &r, &vcon),
            words(&s, &r, &wrd),
        ];
        all.extend(Step::ALL.iter().map(|st| step(&s, &r, &lib, *st, on, &opts)));
        for w in all {
            let text = serde_json::to_string(&w).unwrap();
            assert!(!text.contains("secret") && !text.contains("987654321"), "{text}");
            assert!(w.guess > 0.0, "{text}");
        }
    }

    #[test]
    fn what_decides_the_time_tells_runs_apart() {
        let (_d, s, r, lib) = bare();
        let job = ImageJob { prompt: "a".into(), width: 1024, height: 1024, ..Default::default() };
        let base = image(&s, &r, &job);
        assert_eq!(base, image(&s, &r, &ImageJob { prompt: "b".into(), seed: Some(3), ..job.clone() }));
        for other in [
            ImageJob { steps: 30, ..job.clone() },
            ImageJob { batch: 4, ..job.clone() },
            ImageJob { width: 2048, height: 2048, ..job.clone() },
            ImageJob { turbo: true, ..job.clone() },
        ] {
            assert_ne!(base, image(&s, &r, &other));
        }
        // Redraw at 2048² and 0.3 took 272 s (docs/image-studio.md): only that share of the steps runs.
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("p.png");
        image::RgbaImage::new(1024, 1024).save(&src).unwrap();
        let sketched = image(&s, &r, &ImageJob { sketch: Some(src.clone()), ..job.clone() });
        assert_ne!(base, sketched, "a sketch adds a reference image to the work key");
        assert!(sketched.guess > base.guess);
        let redraw = image(&s, &r, &ImageJob { tool: ImageTool::Redraw, source: Some(src), strength: 0.3, ..job });
        assert_eq!(redraw.size, "2048×2048 ×1");
        assert!((redraw.guess - 272.0).abs() < 40.0, "{}", redraw.guess);

        let on = Subject::new(Want::Prop, false);
        let build = |o: RunOptions| step(&s, &r, &lib, Step::Model, on, &o);
        let vecshape = RunOptions { model_engine: Some(ModelEngine::D3v3), res: Some(1024), ..Default::default() };
        assert_eq!(build(vecshape.clone()).guess, 1800.0);
        assert_eq!(build(RunOptions { res: Some(1536), ..vecshape.clone() }).guess, 3700.0);
        assert_eq!(build(RunOptions { d3v3_detail: Some(false), d3v3_paint: Some(false), ..vecshape }).guess, 200.0);
        let pixal = RunOptions { model_engine: Some(ModelEngine::Pixal3d), res: Some(1024), ..Default::default() };
        assert_eq!(build(pixal.clone()).guess, 240.0);
        assert!(build(RunOptions { shape_steps: Some(40), texture_steps: Some(40), ..pixal }).guess > 500.0);

        // Prompt helper: enabling thinking separates timing history and increases the first-run guess.
        let wrd = WordsJob { task: WordsTask::Improve, ..Default::default() };
        let w_off = words(&s, &r, &wrd);
        let mut s_think = s.clone();
        s_think.model_sets.helper.sets[0].recipe.helper.thinking = Some(true);
        s_think.model_sets.helper.sets[0].recipe.helper.effort = Some(ThinkingEffort::Low);
        s_think.model_sets.helper.sets[0].recipe.helper.thinking_budget = Some(ThinkingBudget::Tokens(4_096));
        let r_think = Resolved::new(&s_think);
        let w_on = words(&s_think, &r_think, &wrd);
        assert_ne!(w_off, w_on);
        assert!(w_on.guess > w_off.guess);
        // DescribeSong uses the captioner, not the prompt helper's thinking setting.
        let song = WordsJob { task: WordsTask::DescribeSong, ..Default::default() };
        assert_eq!(words(&s, &r, &song), words(&s_think, &r_think, &song));
    }

    #[test]
    fn a_batch_in_the_library_is_one_run() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("p.png");
        std::fs::write(&f, b"x").unwrap();
        let rec = |i: u32| {
            let v = serde_json::json!({ "tool": "generate", "batch_index": i, "seconds_for_all": 108.0, "steps": 8, "cfg_scale": 1.0,
                "width": 1344, "height": 736, "loras": [], "references": [], "strength": 1.0, "transparent": "None" });
            let mut r = Record::new("picture", "stable-diffusion.cpp sd-server", FileRef::of(&f).unwrap(), &[], v);
            r.seconds = Some(27.0);
            r
        };
        let (w, secs) = image_from(&rec(0), "sd".into(), "turbo".into()).unwrap();
        assert_eq!((w.size.as_str(), secs), ("1344×736 ×4", 108.0));
        assert!((w.guess / secs - 1.0).abs() < 0.2, "{}", w.guess);
        assert!(image_from(&rec(1), "sd".into(), "turbo".into()).is_none());
    }
}
