//! The Image studio's tools (docs/image-studio.md#engine): each run is one `sd-server`
//! job with Qwen-Image 2.1, its pictures become Picture versions of a picture asset with a record, and
//! the masks and marks it used are kept beside them.
//!
//! The server is started on the first Image job and kept between jobs ([`Studio`]); the GPU worker
//! stops it before any other GPU task and after some idle minutes.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::Library;
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::settings::{FastWay, Recipe, SetModel};
use artlab_core::{Asset, Settings};
use artlab_engines::catalog::{QwenImageFiles, Resolved, SD_VULKAN};
use artlab_engines::sd_server::{self, ImageRequest, JobStatus, Lora, Preview, SdServer, ServerConfig};
use artlab_engines::{Progress, process::Cancelled};
use artlab_geo::studio::{self, Margins};
use image::{GrayImage, RgbaImage};
use tokio_util::sync::CancellationToken;

use super::{On, log_path, ready, work_dir};

/// The Image studio's tools. Upscale and Cut out run without Qwen-Image (Real-ESRGAN, BEN3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageTool {
    /// Text to pictures.
    Generate,
    /// Change a picture by a sentence, optionally pointed at with drawn marks.
    Edit,
    /// Redraw only a painted area.
    Inpaint,
    /// One to ten pictures into one.
    Compose,
    /// Draw past the edges.
    Extend,
    /// Finish: enlarge with Real-ESRGAN (×2 or ×4).
    Upscale,
    /// Finish: a transparent copy, cut out with BEN3.
    CutOut,
    /// Finish: enlarge, then let Qwen-Image redraw lightly at the bigger size ("Redraw details").
    Redraw,
}

impl ImageTool {
    pub const ALL: [Self; 8] =
        [Self::Generate, Self::Edit, Self::Inpaint, Self::Compose, Self::Extend, Self::Upscale, Self::CutOut, Self::Redraw];

    pub fn label(self) -> &'static str {
        match self {
            Self::Generate => "Generate",
            Self::Edit => "Edit",
            Self::Inpaint => "Inpaint",
            Self::Compose => "Compose",
            Self::Extend => "Extend",
            Self::Upscale => "Upscale",
            Self::CutOut => "Cut out",
            Self::Redraw => "Redraw details",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::Edit => "edit",
            Self::Inpaint => "inpaint",
            Self::Compose => "compose",
            Self::Extend => "extend",
            Self::Upscale => "upscale",
            Self::CutOut => "cutout",
            Self::Redraw => "redraw",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.key() == s)
    }

    /// Whether Qwen-Image 2.1 draws it (Upscale and Cut out run without it).
    pub fn draws(self) -> bool {
        !matches!(self, Self::Upscale | Self::CutOut)
    }

    /// What the queue shows while it runs.
    pub fn doing(self) -> &'static str {
        match self {
            Self::Generate => "Drawing pictures",
            Self::Edit => "Editing a picture",
            Self::Inpaint => "Redrawing an area",
            Self::Compose => "Composing pictures",
            Self::Extend => "Extending a picture",
            Self::Upscale => "Enlarging a picture",
            Self::CutOut => "Cutting out a picture",
            Self::Redraw => "Redrawing details",
        }
    }
}

/// How closely Image › Generate follows a sketch (docs/image-studio.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SketchFollow {
    /// Follow the sketch's lines, shapes and placement closely.
    Close,
    /// Keep the sketch's composition and main shapes while rendering naturally.
    #[default]
    Balanced,
    /// Use the sketch as a rough layout guide.
    Loose,
}

impl SketchFollow {
    pub fn key(self) -> &'static str {
        match self {
            Self::Close => "close",
            Self::Balanced => "balanced",
            Self::Loose => "loose",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s {
            "close" => Some(Self::Close),
            "balanced" => Some(Self::Balanced),
            "loose" => Some(Self::Loose),
            _ => None,
        }
    }
}

/// How a transparent picture is made (docs/image-studio.md#engine: Qwen's RGBA mode is soft at the edges on the
/// person's weights, so a cut-out of a picture on a plain background is the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transparency {
    #[default]
    None,
    /// Drawn on a plain background, then cut out with BEN3 (sharp edges, under a second).
    CutOut,
    /// Qwen-Image 2.1's own RGBA output (soft, but keeps hair, glass and smoke see-through).
    Qwen,
}

/// What an Edit is for, when it isn't a person's own (Extract, docs/image-studio.md#extract).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum EditWay {
    #[default]
    Plain,
    /// The source is a cut-out whose missing parts are drawn: the model sees it on plain grey, with room around it. Most room on the
    /// sides (left, top, right, bottom) where it was cut off by the picture's edge.
    Complete([bool; 4]),
    /// The things under these masks (SAM 3's cells) are taken out: the picture changes only there and where their shadows were.
    Empty(Vec<GrayImage>),
}

/// One run of an Image tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageJob {
    pub tool: ImageTool,
    /// What to draw, or what to change.
    pub prompt: String,
    /// Words to stay away from.
    pub negative: String,
    /// Generate and Compose: the size; 0 means the default (1024²) or, for Compose, picture 1's shape.
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub seed: Option<u64>,
    /// Pictures in one run (Generate), each its own version.
    pub batch: u32,
    pub transparent: Transparency,
    /// Generate: a sketch that guides the picture's layout and shapes. A `.json` beside it with the same stem
    /// (the studio's drawn strokes) is kept with the result too.
    pub sketch: Option<PathBuf>,
    /// Generate: how closely to follow [`Self::sketch`].
    pub sketch_follow: SketchFollow,
    /// Edit, Inpaint, Extend: the picture worked on.
    pub source: Option<PathBuf>,
    /// Edit: marks (RGBA, transparent where nothing is drawn), drawn into the picture the model reads.
    /// A `.json` beside it with the same stem (the studio's shapes) is kept with the result too.
    pub marks: Option<PathBuf>,
    /// Edit: what the marks are ("red circle", "blue note"), for the sentence that asks the model to leave
    /// them out; empty: "the marks drawn on the picture".
    pub mark_names: Vec<String>,
    /// Inpaint: white where the picture is redrawn.
    pub mask: Option<PathBuf>,
    /// Inpaint: how much the area may change (0..1).
    pub strength: f32,
    /// Soften the mask's edge by this many pixels before pasting back.
    pub soft_edge: f32,
    /// Keep every pixel outside the marked or masked area, or the original part of an extended
    /// picture, exactly as it was.
    pub keep_outside: bool,
    /// Compose: the pictures in order; Edit: pictures to borrow from after the source.
    pub references: Vec<PathBuf>,
    /// Extend: what is added on each side.
    pub margins: Margins,
    /// Upscale: 2 or 4; Redraw: how many times bigger (capped at 2048² pixels).
    pub scale: u32,
    /// Cut out: crop to the subject (with a margin) instead of keeping the picture's size.
    pub crop: bool,
    pub loras: Vec<Lora>,
    /// The words the person typed, when the prompt is a rewrite of them (Compose's @names): the new
    /// asset's name and the record's "typed". Empty: the prompt.
    pub typed: String,
    /// Draw Fast, as the set's recipe says (docs/setup-and-models.md#model-sets): Default's is Qwen-Image 2.1 Turbo, 8 steps on its fixed
    /// schedule, guidance 1 (docs/image-studio.md). `steps` and `cfg_scale` are ignored.
    pub turbo: bool,
    /// The Qwen-Image 2.1 set to draw with (docs/setup-and-models.md#model-sets); None: the one in use.
    pub set: Option<String>,
    pub way: EditWay,
}

impl ImageJob {
    /// What the person typed (the prompt unless `typed` says otherwise).
    pub fn typed_words(&self) -> &str {
        if self.typed.trim().is_empty() { self.prompt.trim() } else { self.typed.trim() }
    }
}

impl Default for ImageJob {
    fn default() -> Self {
        Self {
            tool: ImageTool::Generate,
            prompt: String::new(),
            negative: String::new(),
            width: 0,
            height: 0,
            steps: DRAFT_STEPS,
            cfg_scale: CFG_SCALE,
            seed: None,
            batch: 1,
            transparent: Transparency::None,
            sketch: None,
            sketch_follow: SketchFollow::Balanced,
            source: None,
            marks: None,
            mark_names: Vec::new(),
            mask: None,
            strength: 1.0,
            soft_edge: 4.0,
            keep_outside: true,
            references: Vec::new(),
            margins: Margins::default(),
            scale: 2,
            crop: false,
            loras: Vec::new(),
            typed: String::new(),
            turbo: false,
            set: None,
            way: EditWay::Plain,
        }
    }
}

/// Qwen-Image 2.1's steps for a draft (1024-class): 108 s a picture (docs/image-studio.md#engine).
pub const DRAFT_STEPS: u32 = 20;
/// Edits and inpaints draw at 12 steps, as the 3D pipeline's edits do (docs/images-for-3d.md#the-picture-models).
pub const EDIT_STEPS: u32 = 12;
pub const CFG_SCALE: f32 = 4.0;
/// Qwen-Image 2.1 Turbo's steps (its sigma schedule) and guidance (the model card: CFG 1).
pub const TURBO_STEPS: u32 = 8;
pub const TURBO_CFG: f32 = 1.0;
/// Pictures are drawn at about this many pixels unless the job asks for more (edits of a big photo are
/// drawn at this size and scaled back).
pub const WORK_PIXELS: u64 = 1024 * 1024;
/// The most pixels a picture may be drawn at (2048², the model card's "native 2K").
pub const MAX_PIXELS: u64 = 2048 * 2048;
/// Compose: the reference pixels all pictures together may take. Three 1024² references don't leave
/// room for the prefix cache on 16 GB and run at 28.7 s a step (docs/image-studio.md#engine).
pub const COMPOSE_REF_PIXELS: u64 = 3 * 512 * 512;
/// Redraw details: how much Qwen-Image may change the enlarged picture (docs/image-studio.md).
pub const REDRAW_STRENGTH: f32 = 0.3;
/// Extend: the picture as a reference at about 512² (a full-size one beside a big canvas pushes sd.cpp into
/// streaming the weights, 48.8 s a step: docs/image-studio.md#engine).
pub const EXTEND_REF_PIXELS: u64 = 512 * 512;
/// Sketch-to-image reference pixel budgets: smaller budgets coarsen Qwen-Image 2.1's spatial VAE alignment
/// so Balanced and Loose follow composition rather than tracing individual strokes.
pub const SKETCH_BALANCED_REF_PIXELS: u32 = 512 * 512;
pub const SKETCH_LOOSE_REF_PIXELS: u32 = 256 * 256;

/// Qwen's own wording for a transparent picture (the model card, sd.cpp's Qwen-Image 2.1 guide).
pub fn rgba_prompt(prompt: &str) -> String {
    let p = prompt.trim().trim_end_matches('.');
    format!("This is an RGBA image with transparency. {p}. The image has alpha channel and the background is transparent.")
}

/// Wording that tells Qwen-Image 2.1 to turn a reference sketch into a finished picture matching `prompt`.
pub fn sketch_prompt(prompt: &str, follow: SketchFollow) -> String {
    let p = prompt.trim().trim_end_matches('.');
    match follow {
        SketchFollow::Close => {
            format!("Turn this sketch into a finished picture: {p}. Follow the sketch's lines, shapes, proportions and placement closely.")
        }
        SketchFollow::Balanced => {
            format!(
                "Turn this sketch into a finished picture: {p}. Keep the sketch's overall composition and main elements, refining proportions, perspective and details naturally."
            )
        }
        SketchFollow::Loose => {
            format!(
                "Create a finished picture inspired loosely by the rough composition of this sketch: {p}. Use the sketch only as a loose starting idea for where major elements sit, freely reimagining shapes, proportions, perspective and details instead of tracing the sketch lines."
            )
        }
    }
}

/// The words added when a picture is drawn to be cut out afterwards.
pub const PLAIN_BACKGROUND: &str = "on a plain light grey background";

/// The sd-server kept between Image jobs.
#[derive(Default)]
pub struct Studio {
    server: Option<SdServer>,
    /// The log it writes to: hidden work has its own (docs/hidden-assets.md#encryption).
    log: PathBuf,
}

impl Studio {
    pub fn running(&mut self) -> bool {
        self.server.as_mut().is_some_and(|s| s.alive())
    }

    /// The running server's log.
    pub fn log(&self) -> Option<&Path> {
        self.server.as_ref().map(|_| self.log.as_path())
    }

    /// Stop the server (before another GPU task, or when idle).
    pub async fn stop(&mut self) {
        if let Some(s) = self.server.take() {
            s.stop().await;
        }
    }

    async fn server(&mut self, config: ServerConfig, log: &Path, on: On<'_>, cancel: &CancellationToken) -> Result<&mut SdServer> {
        let same = self.server.as_mut().is_some_and(|s| {
            s.alive()
                && self.log == log
                && s.config.files == config.files
                && s.config.lora_dir == config.lora_dir
                && s.config.tae == config.tae
        });
        if !same {
            self.stop().await;
            on(Progress::new("Starting Qwen-Image 2.1", Some(0.0)));
            self.server = Some(SdServer::start(config, log, cancel).await?);
            self.log = log.to_path_buf();
        }
        Ok(self.server.as_mut().unwrap())
    }
}

/// The LoRA folder of Qwen-Image's set in use: the set's, Default's, else a `lora`, `loras` or `Lora` folder beside
/// Qwen-Image's files.
pub fn lora_dir(_s: &Settings, r: &Resolved) -> Option<PathBuf> {
    r.lora_dir(SetModel::QwenImage)
}

/// The LoRA files in `dir` (paths relative to it, as the server takes them).
pub fn loras_in(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("safetensors" | "gguf")))
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn open_rgba(p: &Path) -> Result<RgbaImage> {
    Ok(artlab_geo::picture::open(p).with_context(|| format!("reading {}", p.display()))?.to_rgba8())
}

/// What a job sends to the server and how its pictures are finished afterwards.
struct Prepared {
    request: ImageRequest,
    /// The source as it was (Edit, Inpaint, Extend): results are pasted into it or scaled back to it.
    original: Option<RgbaImage>,
    /// White where the drawn picture is kept when `keep_outside` (at the drawn size).
    keep: Option<GrayImage>,
    /// Extend: the margins actually used.
    margins: Option<Margins>,
    /// Masks of things taken out ([`EditWay::Empty`]).
    emptied: Vec<GrayImage>,
    /// Unscaled padded canvas dimensions for [`EditWay::Complete`] (at the extracted cut-out's pixel scale).
    complete_size: Option<(u32, u32)>,
    /// Redraw: the source's alpha at the drawn size, put back on the result.
    alpha: Option<GrayImage>,
    /// Files the record lists as inputs, and files kept beside the result (`suffix`, source).
    inputs: Vec<PathBuf>,
    beside: Vec<(&'static str, PathBuf)>,
}

fn prepare(job: &ImageJob, work: &Path, seed: u64, recipe: &Recipe) -> Result<Prepared> {
    ensure!(!job.prompt.trim().is_empty(), "Say what to draw first.");
    let base_prompt = match (job.transparent, job.tool) {
        (Transparency::CutOut, ImageTool::Generate | ImageTool::Compose) => {
            format!("{}, {PLAIN_BACKGROUND}", job.prompt.trim().trim_end_matches('.'))
        }
        _ => job.prompt.trim().to_string(),
    };
    let sketched =
        if job.tool == ImageTool::Generate && job.sketch.is_some() { sketch_prompt(&base_prompt, job.sketch_follow) } else { base_prompt };
    let prompt = match job.transparent {
        Transparency::Qwen => rgba_prompt(&sketched),
        _ => sketched,
    };
    let mut req = ImageRequest {
        prompt,
        negative_prompt: job.negative.trim().to_string(),
        steps: job.steps.clamp(1, 60),
        cfg_scale: job.cfg_scale.clamp(0.0, 20.0),
        sampler: "euler".into(),
        seed,
        batch: 1,
        strength: 1.0,
        loras: job.loras.clone(),
        preview: Preview::Proj,
        ..Default::default()
    };
    let draw = if job.turbo { &recipe.fast.draw } else { &recipe.standard };
    if let Some(sampler) = &draw.sampler {
        req.sampler = sampler.clone();
    }
    if job.turbo {
        req.steps = draw.steps.unwrap_or(TURBO_STEPS);
        req.cfg_scale = draw.guidance.unwrap_or(TURBO_CFG);
        // The Turbo model's own schedule, unless the set brings its own sigmas or other steps.
        let turbo = matches!(recipe.fast.way, Some(FastWay::Turbo) | None);
        if turbo && req.steps == TURBO_STEPS {
            req.custom_sigmas = sd_server::TURBO_SIGMAS.to_vec();
        }
    }
    if let Some(sigmas) = draw.sigmas.as_ref().filter(|s| s.len() > 1) {
        req.custom_sigmas = sigmas.clone();
    }
    let mut p = Prepared {
        request: req.clone(),
        original: None,
        keep: None,
        margins: None,
        emptied: Vec::new(),
        complete_size: None,
        alpha: None,
        inputs: Vec::new(),
        beside: Vec::new(),
    };
    let source = || -> Result<(PathBuf, RgbaImage)> {
        let src = job.source.clone().context("Pick the picture to work on first.")?;
        let img = open_rgba(&src)?;
        Ok((src, img))
    };
    match job.tool {
        ImageTool::Generate => {
            if let Some(sketch) = &job.sketch {
                let img = open_rgba(sketch)?;
                let (w, h) = if job.width == 0 || job.height == 0 {
                    studio::working_size(img.width(), img.height(), WORK_PIXELS)
                } else {
                    (job.width, job.height)
                };
                (req.width, req.height) = fit_pixels(w, h);
                // Composite any transparency onto white paper so transparent line-art PNGs read cleanly,
                // then soften and coarsen the reference according to `sketch_follow` so Qwen-Image 2.1
                // doesn't lock onto crisp pixel lines when Loose or Balanced is chosen.
                let flat = artlab_geo::sketch::on_paper(&img);
                let conditioned = match job.sketch_follow {
                    SketchFollow::Close => flat,
                    SketchFollow::Balanced => artlab_geo::sketch::soften(&flat, 0.004, 0.85),
                    SketchFollow::Loose => artlab_geo::sketch::soften(&flat, 0.012, 0.65),
                };
                let sketch_ref = work.join("image-sketch.png");
                conditioned.save(&sketch_ref)?;
                req.references = vec![sketch_ref];
                req.ref_image_pixels = match job.sketch_follow {
                    SketchFollow::Close => {
                        if (req.width as u64) * (req.height as u64) > WORK_PIXELS {
                            WORK_PIXELS as u32
                        } else {
                            0
                        }
                    }
                    SketchFollow::Balanced => SKETCH_BALANCED_REF_PIXELS,
                    SketchFollow::Loose => SKETCH_LOOSE_REF_PIXELS,
                };
                p.inputs.push(sketch.clone());
                p.beside.push(("sketch.png", sketch.clone()));
                let doc = sketch.with_extension("json");
                if doc.is_file() {
                    p.beside.push(("sketch.json", doc));
                }
            } else {
                let (w, h) = if job.width == 0 || job.height == 0 { (1024, 1024) } else { (job.width, job.height) };
                (req.width, req.height) = fit_pixels(w, h);
            }
            req.batch = job.batch.clamp(1, 8);
        }
        ImageTool::Edit => {
            let (src, mut img) = source()?;
            if let EditWay::Complete(edge) = job.way {
                let (wide, unscaled) = artlab_geo::extract::with_room_sized(&img, edge, WORK_PIXELS)
                    .context("There is nothing in this picture to complete.")?;
                p.complete_size = Some(unscaled);
                img = image::DynamicImage::from(artlab_geo::brush::on_grey(&wide, artlab_geo::brush::BACKDROP_GREY)).to_rgba8();
            }
            (req.width, req.height) = studio::working_size(img.width(), img.height(), WORK_PIXELS);
            let mut reference = img.clone();
            if let Some(m) = &job.marks {
                let marks = open_rgba(m)?;
                reference = studio::with_marks(&img, &marks);
                if let EditWay::Empty(masks) = &job.way {
                    p.emptied = masks.clone();
                } else if job.keep_outside {
                    let area = studio::marked_area(&studio::with_marks(&RgbaImage::new(img.width(), img.height()), &marks), 24);
                    p.keep = Some(studio::feather(&area, job.soft_edge.max(1.0) * 4.0));
                }
                p.beside.push(("marks.png", m.clone()));
                let shapes = m.with_extension("json");
                if shapes.is_file() {
                    p.beside.push(("marks.json", shapes));
                }
                // The marks only point; the spike's edit left them out when asked to (docs/image-studio.md#engine).
                let said = req.prompt.trim_end();
                let stop = if said.ends_with(['.', '!', '?']) { "" } else { "." };
                req.prompt = format!("{said}{stop} {}", artlab_geo::marks::removal_sentence(&job.mark_names));
            }
            let marked = work.join("image-reference.png");
            reference.save(&marked)?;
            // The server reads the pictures itself (stb_image) and would take a sideways phone photo as it is stored.
            let borrowed = artlab_geo::picture::upright_all(&job.references, work, "image-borrowed")?;
            req.references = std::iter::once(marked).chain(borrowed).collect();
            ensure!(req.references.len() <= sd_server::MAX_REFERENCES, "Qwen-Image 2.1 reads at most ten pictures at once.");
            p.inputs.push(src);
            p.inputs.extend(job.references.iter().cloned());
            p.original = Some(img);
        }
        ImageTool::Inpaint => {
            let (src, img) = source()?;
            let mask_path = job.mask.clone().context("Paint the area to redraw first.")?;
            let mask = artlab_geo::picture::open(&mask_path).with_context(|| format!("reading {}", mask_path.display()))?.to_luma8();
            let mask = image::imageops::resize(&mask, img.width(), img.height(), image::imageops::FilterType::Triangle);
            ensure!(mask.pixels().any(|v| v.0[0] > 127), "Paint the area to redraw first.");
            (req.width, req.height) = studio::working_size(img.width(), img.height(), WORK_PIXELS);
            let grown = studio::grow_by(&mask, artlab_geo::brush::GROW_PX);
            // The brush's way (docs/images-for-3d.md#the-picture-models): the engine starts from the picture and redraws only the mask,
            // reading the picture with that area blanked to grey (docs/image-studio.md#engine).
            let init = work.join("image-init.png");
            let m = work.join("image-mask.png");
            let guide = work.join("image-guide.png");
            // The engine gets them at the size it draws at; the result is scaled back.
            let (dw, dh) = (req.width, req.height);
            let flat = artlab_geo::brush::opaque(&image::DynamicImage::ImageRgba8(img.clone()));
            let flat = image::imageops::resize(&flat, dw, dh, image::imageops::FilterType::Lanczos3);
            let small = image::imageops::resize(&grown, dw, dh, image::imageops::FilterType::Triangle);
            flat.save(&init)?;
            small.save(&m)?;
            artlab_geo::brush::guide(&flat, &small).save(&guide)?;
            req.init = Some(init);
            req.mask = Some(m);
            req.strength = job.strength.clamp(0.05, 1.0);
            req.references = vec![guide];
            if job.keep_outside {
                p.keep = Some(studio::feather(&grown, job.soft_edge));
            }
            p.inputs.push(src);
            p.beside.push(("mask.png", mask_path));
            p.original = Some(img);
        }
        ImageTool::Compose => {
            ensure!(!job.references.is_empty(), "Add the pictures to compose first.");
            ensure!(job.references.len() <= sd_server::MAX_REFERENCES, "Qwen-Image 2.1 reads at most ten pictures at once.");
            let first = open_rgba(&job.references[0])?;
            let (w, h) = if job.width == 0 || job.height == 0 {
                studio::working_size(first.width(), first.height(), WORK_PIXELS)
            } else {
                (job.width, job.height)
            };
            (req.width, req.height) = fit_pixels(w, h);
            let per = (COMPOSE_REF_PIXELS / job.references.len() as u64).min(1024 * 1024);
            req.ref_image_pixels = per as u32;
            req.references = artlab_geo::picture::upright_all(&job.references, work, "image-compose")?;
            p.inputs.extend(job.references.iter().cloned());
        }
        ImageTool::Extend => {
            let (src, img) = source()?;
            let m = job.margins;
            ensure!(m.left + m.top + m.right + m.bottom > 0, "Say how far to extend the picture first.");
            let (canvas, mask, used) = studio::extend_canvas(&img, m, 32);
            ensure!((canvas.width() as u64 * canvas.height() as u64) <= MAX_PIXELS, "The extended picture would be over 2048×2048 pixels.");
            let init = work.join("image-init.png");
            let mpath = work.join("image-mask.png");
            canvas.save(&init)?;
            mask.save(&mpath)?;
            (req.width, req.height) = canvas.dimensions();
            req.init = Some(init);
            req.mask = Some(mpath);
            req.strength = 1.0;
            // The picture itself as a small reference: without it the new border comes out brighter than the
            // picture (a tone step at the seam); greyed borders in the reference are copied as grey (docs/image-studio.md#engine).
            req.references = vec![artlab_geo::picture::upright(&src, work, "image-source")?];
            req.ref_image_pixels = EXTEND_REF_PIXELS as u32;
            if job.keep_outside {
                // The original pixels come back except in the overlap, which blends.
                p.keep = Some(studio::feather(&mask, 12.0));
            }
            p.margins = Some(used);
            p.inputs.push(src);
            p.original = Some(canvas);
        }
        ImageTool::Redraw => {
            let (src, img) = source()?;
            let k = job.scale.max(1);
            (req.width, req.height) = fit_pixels(img.width() * k, img.height() * k);
            ensure!(
                req.width > img.width() || req.height > img.height(),
                "This picture is already as big as Qwen-Image 2.1 draws (2048×2048 pixels): enlarge it with Real-ESRGAN instead."
            );
            let flat = artlab_geo::brush::opaque(&image::DynamicImage::ImageRgba8(img.clone()));
            let big = image::imageops::resize(&flat, req.width, req.height, image::imageops::FilterType::Lanczos3);
            let init = work.join("image-init.png");
            big.save(&init)?;
            req.init = Some(init);
            req.strength = job.strength.clamp(0.05, 1.0);
            if img.pixels().any(|q| q.0[3] < 255) {
                let a = GrayImage::from_fn(img.width(), img.height(), |x, y| image::Luma([img.get_pixel(x, y).0[3]]));
                p.alpha = Some(image::imageops::resize(&a, req.width, req.height, image::imageops::FilterType::Lanczos3));
            }
            p.inputs.push(src);
        }
        ImageTool::Upscale | ImageTool::CutOut => anyhow::bail!("{} runs without Qwen-Image", job.tool.label()),
    }
    req.vae_tiling = req.width as u64 * req.height as u64 > sd_server::TILE_ABOVE;
    p.request = req;
    Ok(p)
}

/// A requested size snapped to the engine's step and capped at [`MAX_PIXELS`].
pub fn fit_pixels(w: u32, h: u32) -> (u32, u32) {
    studio::working_size(w.clamp(256, 4096), h.clamp(256, 4096), MAX_PIXELS)
}

/// Scale a completed cut-out back from the enlarged working room to the extracted picture's pixel scale,
/// then trim the temporary padding to the same 4 % margin as [`super::extract`].
fn finish_complete(mut pic: RgbaImage, unscaled: Option<(u32, u32)>) -> RgbaImage {
    if let Some((uw, uh)) = unscaled
        && pic.dimensions() != (uw, uh)
    {
        pic = image::imageops::resize(&pic, uw, uh, image::imageops::FilterType::Lanczos3);
    }
    artlab_geo::extract::cropped(&pic, 0.04).unwrap_or(pic)
}

/// The picture a finished job made, finished: scaled back to the source and pasted into it.
fn finish(p: &Prepared, png: &[u8]) -> Result<RgbaImage> {
    let mut drawn = image::load_from_memory(png).context("reading the drawn picture")?.to_rgba8();
    if let Some(a) = &p.alpha
        && a.dimensions() == drawn.dimensions()
    {
        for (q, v) in drawn.pixels_mut().zip(a.pixels()) {
            q.0[3] = v.0[0];
        }
    }
    let Some(original) = &p.original else { return Ok(drawn) };
    let drawn = if drawn.dimensions() != original.dimensions() {
        image::imageops::resize(&drawn, original.width(), original.height(), image::imageops::FilterType::Lanczos3)
    } else {
        drawn
    };
    if !p.emptied.is_empty() {
        return Ok(artlab_geo::extract::without(&p.emptied, original, &drawn));
    }
    Ok(match &p.keep {
        Some(keep) => studio::paste_into(original, &drawn, keep),
        None => drawn,
    })
}

fn models(q: &QwenImageFiles, with_vision: bool) -> Vec<ModelFile> {
    ["diffusion model", "vae", "text encoder", "vision projector"]
        .iter()
        .zip(q.all())
        .filter(|(role, _)| with_vision || **role != "vision projector")
        .map(|(role, p)| ModelFile { role: (*role).into(), file: p.display().to_string(), sha256: None })
        .collect()
}

/// Run `job` into `asset` (a picture asset): every picture it makes becomes a Picture version.
/// Returns the new versions (relative to the asset folder), in order.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    studio_: &mut Studio,
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    asset: &Asset,
    job: &ImageJob,
    on: On<'_>,
    on_preview: &mut (dyn FnMut(u32, Vec<u8>) + Send),
    cancel: &CancellationToken,
) -> Result<Vec<PathBuf>> {
    if !job.tool.draws() {
        return without_server(r, lib, asset, job, on, cancel).await.map(|v| vec![v]);
    }
    let r = &r.with_set(SetModel::QwenImage, job.set.as_deref());
    let set_name = r.set(SetModel::QwenImage).name.clone();
    let recipe = r.recipe(SetModel::QwenImage);
    let mut files = r.qwen_image().map_err(|missing| {
        anyhow::anyhow!("The Image studio needs Qwen-Image 2.1's files ({set_name}): {}. Set them in Setup › Image.", missing.join("; "))
    })?;
    let mut fast_lora = None;
    if job.turbo {
        match &recipe.fast.way {
            // Turbo is its own diffusion model; the server restarts with it (under a second, the weights load lazily).
            Some(FastWay::Turbo) | None => {
                files.diffusion = r.qwen_turbo().context("Fast needs Qwen-Image 2.1 Turbo: install it in Setup.")?;
            }
            Some(FastWay::Lora { file, strength }) => {
                let dir = lora_dir(s, r).context("Fast in this set uses a LoRA: set the LoRA folder in Setup › Image.")?;
                let rel = file.strip_prefix(&dir).map_err(|_| {
                    anyhow::anyhow!("The set's Fast LoRA {} has to be in the LoRA folder {}.", file.display(), dir.display())
                })?;
                ensure!(file.is_file(), "The set's Fast LoRA {} isn't there.", file.display());
                fast_lora = Some(Lora { path: rel.to_string_lossy().into_owned(), multiplier: *strength });
            }
            Some(FastWay::BuiltIn) => {}
        }
    }
    ready(&r.sd_server, "sd-server (stable-diffusion.cpp)")?;
    if job.transparent == Transparency::CutOut {
        // Checked before drawing, so a missing cut-out engine doesn't throw a finished picture away.
        use artlab_engines::catalog::{BEN3, PIXAL3D_VK};
        ready(&r.trellis_cli, PIXAL3D_VK.label)?;
        super::weights_ready(&BEN3, &r.models_dir)?;
        let ben3_missing = artlab_engines::ben3::missing_gguf(&r.models_dir);
        ensure!(ben3_missing.is_empty(), "{} is not converted yet. Open Setup to finish its install.", BEN3.label);
    }
    let work = work_dir(lib, asset)?;
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let mut p = prepare(job, &work, seed, &recipe)?;
    p.request.loras.extend(fast_lora.clone());
    let tae = r.taeqi();
    if tae.is_some() {
        p.request.preview = Preview::Tae;
    }
    let first = lib.next_version_path(asset, Step::Picture, ".png");
    let log = log_path(lib, asset, &first);
    let config =
        ServerConfig { sd_server: r.sd_server.clone(), files: files.clone(), lora_dir: lora_dir(s, r), tae, port: sd_server::free_port()? };
    let server_log = lib.logs().join("sd-server.log");
    let server = studio_.server(config, &server_log, on, cancel).await?;
    let started = std::time::Instant::now();
    let mut last_preview = 0;
    let done: JobStatus = server
        .generate(&p.request, cancel, |j| {
            on(j.progress.clone());
            if let Some((step, png)) = &j.preview
                && *step != last_preview
            {
                last_preview = *step;
                on_preview(*step, png.clone());
            }
        })
        .await
        .inspect_err(|e| {
            if e.downcast_ref::<Cancelled>().is_none() {
                tracing::warn!("image job failed: {e:#}");
            }
        })?;
    ensure!(!done.images.is_empty(), "Qwen-Image 2.1 finished without a picture.");
    std::fs::create_dir_all(log.parent().unwrap())?;
    std::fs::write(
        &log,
        format!("{:#}\n", serde_json::json!({ "tool": job.tool.key(), "seconds": done.seconds, "server_log": server_log })),
    )?;

    let mut made = Vec::new();
    let mut asset = asset.clone();
    for (i, png) in done.images.iter().enumerate() {
        let rel = lib.next_version_path(&asset, Step::Picture, ".png");
        let out = lib.abs(&asset, &rel);
        let mut pic = finish(&p, png)?;
        if job.transparent == Transparency::CutOut {
            let flat = work.join("image-flat.png");
            pic.save(&flat)?;
            on(Progress::new("Cutting out", Some(1.0)));
            super::cut_out(r, lib, &asset, &flat, &out, &log, on, cancel).await?;
            // The cut-out engine crops to the subject (for the 3D steps); here the picture keeps its size.
            let cut = open_rgba(&out)?;
            pic = artlab_geo::studio::uncrop(&pic, &cut).unwrap_or(cut);
            if matches!(job.way, EditWay::Complete(_)) {
                // Scale back from the enlarged working room to the extracted picture's own resolution,
                // then trim the room around it.
                pic = finish_complete(pic, p.complete_size);
            }
        }
        pic.save(&out)?;
        for (suffix, src) in &p.beside {
            std::fs::copy(src, lib.abs(&asset, &rel.with_extension(suffix))).ok();
        }
        let mut settings = serde_json::json!({
            "tool": job.tool.key(),
            "prompt": p.request.prompt, "typed": job.typed_words(), "negative_prompt": p.request.negative_prompt,
            "width": pic.width(), "height": pic.height(), "steps": p.request.steps, "cfg_scale": p.request.cfg_scale,
            "sampler": p.request.sampler, "seed": seed + i as u64, "batch_index": i,
            "strength": p.request.strength, "keep_outside": job.keep_outside,
            "references": p.inputs.iter().map(|q| q.display().to_string()).collect::<Vec<_>>(),
            "ref_image_pixels": p.request.ref_image_pixels,
            "transparent": format!("{:?}", job.transparent),
            "margins": p.margins.map(|m| [m.left, m.top, m.right, m.bottom]),
            "loras": p.request.loras.iter().map(|l| serde_json::json!({ "file": l.path, "strength": l.multiplier })).collect::<Vec<_>>(),
            "kept_beside": p.beside.iter().map(|(sfx, _)| rel.with_extension(sfx).display().to_string()).collect::<Vec<_>>(),
            "seconds_for_all": done.seconds,
            "picture_model": if job.turbo && matches!(recipe.fast.way, Some(FastWay::Turbo) | None) { "Qwen-Image 2.1 Turbo" } else { "Qwen-Image 2.1" },
            "turbo": job.turbo,
            "model_set": set_name,
        });
        if (pic.width(), pic.height()) != (p.request.width, p.request.height) {
            settings["drawn_width"] = p.request.width.into();
            settings["drawn_height"] = p.request.height.into();
        }
        if job.tool == ImageTool::Generate && job.sketch.is_some() {
            settings["sketch_follow"] = job.sketch_follow.key().into();
        }
        let mut keys = vec!["qwen-image-2.1", "stable-diffusion.cpp"];
        if job.transparent == Transparency::CutOut {
            keys.push("ben3");
        }
        let mut rec = Record::new("picture", "stable-diffusion.cpp sd-server", FileRef::of(&out)?, &keys, settings);
        rec.engine_version = Some(SD_VULKAN.version.into());
        rec.models = models(&files, !p.request.references.is_empty());
        rec.seconds = done.seconds.map(|v| v as f64 / done.images.len() as f64);
        for input in &p.inputs {
            rec.inherit_licences(input);
            rec.inputs.push(FileRef::of(input)?);
        }
        for l in &p.request.loras {
            rec.models.push(ModelFile { role: "LoRA".into(), file: l.path.clone(), sha256: None });
        }
        rec.write()?;
        lib.set_step(&mut asset, Step::Picture, artlab_core::StepState::Done, Some(rel.clone()), done.seconds.map(|v| v as f64))?;
        made.push(rel);
    }
    // The first of a batch is the one shown.
    if made.len() > 1
        && let Some(i) = asset.step(Step::Picture).and_then(|rec| rec.versions.iter().position(|v| *v == made[0]))
    {
        lib.use_version(&mut asset, Step::Picture, i)?;
    }
    tracing::info!("{} made {} picture(s) in {:.0?}", job.tool.label(), made.len(), started.elapsed());
    Ok(made)
}

/// A BEN3 matte of `src` at its own size, written to `out` (RGBA: the picture with the subject opaque).
/// Inpaint's quick masks (Subject, Background) come from it; no version is made.
pub(crate) async fn matte(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    src: &Path,
    out: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<()> {
    let work = work_dir(lib, asset)?;
    let cut = work.join("matte-cut.png");
    super::cut_out(r, lib, asset, src, &cut, &work.join("matte.log"), on, cancel).await?;
    let pic = open_rgba(src)?;
    let cut_img = open_rgba(&cut)?;
    let whole = if cut_img.dimensions() == pic.dimensions() { cut_img } else { studio::uncrop(&pic, &cut_img).unwrap_or(cut_img) };
    whole.save(out)?;
    Ok(())
}

/// Upscale and Cut out: a new Picture version made by Real-ESRGAN or BEN3, no Qwen-Image.
async fn without_server(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    job: &ImageJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let src = job.source.clone().context("Pick the picture first.")?;
    ensure!(src.is_file(), "The picture is missing: {}", src.display());
    let rel = lib.next_version_path(asset, Step::Picture, ".png");
    let log = log_path(lib, asset, &rel);
    let started = std::time::Instant::now();
    match job.tool {
        ImageTool::Upscale => {
            super::upscale(r, lib, asset, job.scale, &src, &rel, &log, on, cancel).await?;
        }
        ImageTool::CutOut => {
            let out = lib.abs(asset, &rel);
            let work = work_dir(lib, asset)?;
            let cut = work.join("image-cut.png");
            let engine = super::cut_out(r, lib, asset, &src, &cut, &log, on, cancel).await?;
            let pic = open_rgba(&src)?;
            let cut_img = open_rgba(&cut)?;
            // The engine squares the subject for the 3D steps: back to the picture's own size, then cropped if asked.
            let whole = if cut_img.dimensions() == pic.dimensions() { cut_img } else { studio::uncrop(&pic, &cut_img).unwrap_or(cut_img) };
            let done = if job.crop { studio::crop_to_alpha(&whole, 0.04).unwrap_or(whole) } else { whole };
            done.save(&out)?;
            let keys: &[&str] = if engine.starts_with("none") { &[] } else { &["ben3", "pixal3d.cpp"] };
            let (w, h) = done.dimensions();
            let mut rec = Record::new(
                "picture",
                engine,
                FileRef::of(&out)?,
                keys,
                serde_json::json!({ "tool": "cutout", "width": w, "height": h, "crop": job.crop, "typed": job.prompt }),
            );
            rec.inputs.push(FileRef::of(&src)?);
            rec.inherit_licences(&src);
            rec.seconds = Some(started.elapsed().as_secs_f64());
            rec.write()?;
        }
        _ => unreachable!("drawn by Qwen-Image"),
    }
    let mut a = asset.clone();
    lib.set_step(&mut a, Step::Picture, artlab_core::StepState::Done, Some(rel.clone()), Some(started.elapsed().as_secs_f64()))?;
    Ok(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Recipe {
        SetModel::QwenImage.base_recipe()
    }

    #[test]
    fn the_sets_base_recipe_is_todays_values_and_a_set_changes_fast() {
        let b = base();
        assert_eq!((b.standard.steps, b.standard.edit_steps, b.standard.guidance), (Some(DRAFT_STEPS), Some(EDIT_STEPS), Some(CFG_SCALE)));
        assert_eq!((b.fast.draw.steps, b.fast.draw.guidance), (Some(TURBO_STEPS), Some(TURBO_CFG)));
        let w = Path::new("/tmp");
        let job = ImageJob { prompt: "a fox".into(), turbo: true, ..Default::default() };
        // A "turbo" merge: Fast is built in, 6 steps, guidance 1.5, no Turbo schedule.
        let merge = Recipe {
            fast: artlab_core::settings::Fast {
                way: Some(FastWay::BuiltIn),
                draw: artlab_core::settings::Draw { steps: Some(6), guidance: Some(1.5), ..Default::default() },
            },
            ..Default::default()
        }
        .over(&b);
        let p = prepare(&job, w, 1, &merge).unwrap();
        assert_eq!((p.request.steps, p.request.cfg_scale, p.request.custom_sigmas.len()), (6, 1.5, 0));
        // Its own sigmas win over the steps.
        let mut sig = merge.clone();
        sig.fast.draw.sigmas = Some(vec![1.0, 0.6, 0.2, 0.0]);
        assert_eq!(prepare(&job, w, 1, &sig).unwrap().request.custom_sigmas.len(), 4);
    }

    #[test]
    fn transparent_wording() {
        assert_eq!(
            rgba_prompt("a red fox. "),
            "This is an RGBA image with transparency. a red fox. The image has alpha channel and the background is transparent."
        );
    }

    #[test]
    fn prepares_each_tool() {
        let dir = tempfile::tempdir().unwrap();
        let w = dir.path();
        let src = w.join("src.png");
        RgbaImage::from_pixel(1000, 600, image::Rgba([90, 90, 90, 255])).save(&src).unwrap();
        let generate = ImageJob {
            prompt: "a fox".into(),
            width: 2048,
            height: 2048,
            batch: 3,
            transparent: Transparency::CutOut,
            ..Default::default()
        };
        let p = prepare(&generate, w, 5, &base()).unwrap();
        assert_eq!((p.request.width, p.request.height, p.request.batch), (2048, 2048, 3));
        assert!(p.request.custom_sigmas.is_empty());
        let fast = prepare(&ImageJob { turbo: true, steps: 40, ..generate.clone() }, w, 5, &base()).unwrap();
        assert_eq!((fast.request.steps, fast.request.cfg_scale, fast.request.custom_sigmas.len()), (TURBO_STEPS, TURBO_CFG, 9));
        assert!(p.request.vae_tiling);
        assert!(p.request.prompt.ends_with(PLAIN_BACKGROUND));

        let mut marks = RgbaImage::new(1000, 600);
        for x in 100..200 {
            for y in [100, 200] {
                marks.put_pixel(x, y, image::Rgba([255, 0, 0, 255]));
            }
        }
        for y in 100..=200 {
            for x in [100, 199] {
                marks.put_pixel(x, y, image::Rgba([255, 0, 0, 255]));
            }
        }
        let mpath = w.join("marks.png");
        marks.save(&mpath).unwrap();
        let edit = ImageJob {
            tool: ImageTool::Edit,
            prompt: "make the box gold".into(),
            source: Some(src.clone()),
            marks: Some(mpath),
            ..Default::default()
        };
        let p = prepare(&edit, w, 5, &base()).unwrap();
        assert_eq!((p.request.width, p.request.height), (992, 608));
        assert_eq!(p.request.references.len(), 1);
        assert_eq!(p.request.prompt, "make the box gold. Remove the marks drawn on the picture.");
        let keep = p.keep.as_ref().unwrap();
        assert_eq!(keep.get_pixel(150, 150).0[0], 255, "inside the drawn box");
        assert_eq!(keep.get_pixel(800, 500).0[0], 0, "far from it");
        assert!(!p.request.vae_tiling);

        let no_mask = ImageJob { tool: ImageTool::Inpaint, prompt: "x".into(), source: Some(src.clone()), ..Default::default() };
        assert!(prepare(&no_mask, w, 5, &base()).is_err());

        let comp = ImageJob { tool: ImageTool::Compose, prompt: "x".into(), references: vec![src.clone(); 3], ..Default::default() };
        let p = prepare(&comp, w, 5, &base()).unwrap();
        assert_eq!(p.request.ref_image_pixels, 262144);
        assert_eq!((p.request.width, p.request.height), (992, 608));

        let ext = ImageJob {
            tool: ImageTool::Extend,
            prompt: "x".into(),
            source: Some(src.clone()),
            margins: Margins { left: 100, right: 100, ..Default::default() },
            ..Default::default()
        };
        let p = prepare(&ext, w, 5, &base()).unwrap();
        assert_eq!((p.request.width, p.request.height), (1216, 608));
        assert_eq!(p.request.strength, 1.0);
        assert!(p.request.init.is_some() && p.request.mask.is_some());
        assert_eq!(p.request.references.len(), 1);
        assert_eq!(p.request.ref_image_pixels, 262144);

        let redraw = ImageJob {
            tool: ImageTool::Redraw,
            prompt: "x".into(),
            source: Some(src.clone()),
            strength: REDRAW_STRENGTH,
            ..Default::default()
        };
        let p = prepare(&redraw, w, 5, &base()).unwrap();
        assert_eq!((p.request.width, p.request.height), (2016, 1216));
        assert!(p.request.init.is_some() && p.request.mask.is_none() && p.request.references.is_empty());
        assert_eq!(p.request.strength, REDRAW_STRENGTH);
        assert!(p.request.vae_tiling);

        // Sketch to image: matches sketch aspect when no size is given, caps ref pixels at 2K, keeps sketch beside result.
        let sketch = ImageJob {
            tool: ImageTool::Generate,
            prompt: "a red dragon on a cliff".into(),
            sketch: Some(src.clone()),
            sketch_follow: SketchFollow::Close,
            batch: 2,
            ..Default::default()
        };
        let p = prepare(&sketch, w, 5, &base()).unwrap();
        assert_eq!((p.request.width, p.request.height, p.request.batch), (992, 608, 2));
        assert_eq!(p.request.references.len(), 1);
        assert_eq!(p.request.ref_image_pixels, 0);
        assert!(p.request.prompt.contains("Turn this sketch into a finished picture: a red dragon on a cliff"));
        assert!(p.request.prompt.contains("closely"));
        assert_eq!(p.beside.len(), 1);
        assert_eq!(p.beside[0].0, "sketch.png");

        let sketch_2k = ImageJob { width: 2048, height: 2048, transparent: Transparency::CutOut, ..sketch.clone() };
        let p = prepare(&sketch_2k, w, 5, &base()).unwrap();
        assert_eq!(p.request.ref_image_pixels, WORK_PIXELS as u32);
        assert!(p.request.prompt.contains(PLAIN_BACKGROUND));

        let sketch_bal = prepare(&ImageJob { sketch_follow: SketchFollow::Balanced, ..sketch.clone() }, w, 5, &base()).unwrap();
        assert_eq!(sketch_bal.request.ref_image_pixels, SKETCH_BALANCED_REF_PIXELS);
        let sketch_loose = prepare(&ImageJob { sketch_follow: SketchFollow::Loose, ..sketch }, w, 5, &base()).unwrap();
        assert_eq!(sketch_loose.request.ref_image_pixels, SKETCH_LOOSE_REF_PIXELS);
        assert!(sketch_loose.request.prompt.contains("instead of tracing the sketch lines"));
    }

    #[test]
    fn completed_extract_keeps_extracted_resolution() {
        let dir = tempfile::tempdir().unwrap();
        let w = dir.path();
        // A small extracted object: 200 × 300 opaque box with 4 % margin (224 × 324).
        let mut extracted = RgbaImage::new(224, 324);
        for y in 12..312 {
            for x in 12..212 {
                extracted.put_pixel(x, y, image::Rgba([200, 40, 40, 255]));
            }
        }
        let src = w.join("extracted.png");
        extracted.save(&src).unwrap();
        let job = ImageJob {
            tool: ImageTool::Edit,
            prompt: "complete".into(),
            source: Some(src),
            transparent: Transparency::CutOut,
            way: EditWay::Complete([false; 4]),
            keep_outside: false,
            ..Default::default()
        };
        let p = prepare(&job, w, 1, &base()).unwrap();
        // Padded unscaled room: 200 + 2*90 = 380, 300 + 2*90 = 480; enlarged to ~1 MP for Qwen.
        assert_eq!(p.complete_size, Some((380, 480)));
        let orig = p.original.as_ref().unwrap();
        assert!(orig.width() > 380 && orig.height() > 480, "working canvas is enlarged for the model");
        // Simulate a cut-out returned at the enlarged working canvas size with the object in the same relative box.
        let (ow, oh) = orig.dimensions();
        let (x0, x1) = ((90 * ow) / 380, (290 * ow) / 380);
        let (y0, y1) = ((90 * oh) / 480, (390 * oh) / 480);
        let mut cut = RgbaImage::new(ow, oh);
        for y in y0..y1 {
            for x in x0..x1 {
                cut.put_pixel(x, y, image::Rgba([200, 40, 40, 255]));
            }
        }
        let done = finish_complete(cut, p.complete_size);
        // Back at the extracted picture's resolution (224 × 324 ± 2 px for Lanczos resampling).
        assert!(done.width().abs_diff(extracted.width()) <= 2, "{} vs {}", done.width(), extracted.width());
        assert!(done.height().abs_diff(extracted.height()) <= 2, "{} vs {}", done.height(), extracted.height());
    }
}
