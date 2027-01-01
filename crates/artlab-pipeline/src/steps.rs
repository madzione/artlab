//! One function per step. Each reads the current file of the step before it, writes a new
//! version, writes provenance beside it, and returns the new file's path relative to the asset
//! folder. The caller records it in the Library.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use artlab_core::gameready::{GameReadyOptions, Kind, METAL_ROUGH_CAP, Remesher, lato2_vertices};
use artlab_core::library::step_key;
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::settings::{Cleanup, ImageModel, ModelEngine};
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::autoremesher;
use artlab_engines::catalog::{
    AUTOREMESHER, BEN3, FLUX2_KLEIN, LATO2_ENGINE, PIXAL3D_MV, PIXAL3D_SV, PIXAL3D_VK, Resolved, SD_VULKAN, SKINTOKENS, SKINTOKENS_F16,
    UNIMATE_ENGINE, WTIVO_ENGINE,
};
use artlab_engines::pixal3d::{self, ModelProgress};
use artlab_engines::process::Cancelled;
use artlab_engines::process::{self, Control, Invocation};
use artlab_engines::sd::{self, BackendWatch, PictureRequest};
use artlab_engines::wtivo;
use artlab_geo::gameready::{
    Placement, STRAY_EDGE, Source, build_lod_padded, encode_maps, padding_for, pixel_match, tidy, tidy_triangles, to_glb, write_quad_obj,
};
use artlab_geo::mesh::PolyMesh;
use artlab_geo::pixel_match::Settings as PmSettings;
use artlab_geo::unimate::OwnLabels;
use artlab_geo::unimate::body::BodyType;
use tokio_util::sync::CancellationToken;

use crate::{FrontChoice, RunOptions, Side};

type On<'a> = &'a mut (dyn FnMut(Progress) + Send);

mod d3v3_model;
pub use d3v3_model::{built_by_d3v3, engine_ready as d3v3_model_ready, stage_for as d3v3_stage_for};
pub mod extract;
mod fix;
mod hero;
pub use hero::hero_from;
mod refine;
pub use refine::refined_from;
mod texture;
pub use texture::{VIEWS_FILE as TEXTURE_VIEWS_FILE, textured_from};
mod new_move;
pub mod unimate_move;
pub use new_move::run as run_new_move;
pub use new_move::{MoveJob, looks_cyclic};
mod skins;
mod straighten;
pub mod timing;
pub use fix::{FixPreview, fix_clear_previews, fix_discard, fix_keep, fix_preview, fixed_from};
pub use skins::SKINS as SKINS_DIR_NAME;
pub use skins::run as run_skin;
pub use skins::{Skin, SkinJob, SkinRecord, SkinStage, draft_path, skin_base, skin_name, skins_of, write_variants};
pub use straighten::{straighten, straighten_guess, straightened_from};
pub mod films;
pub mod image_studio;
pub mod lato;
pub mod music;
pub mod records;
pub mod seen;
pub mod separate;
mod sheet;
pub mod styles;
pub mod video;
pub mod video_edit;
pub mod voice;
pub mod words;
pub use lato::{Reach as LatoReach, reach as lato_reach};
pub use sheet::{PropReport, SheetPropReady, SheetReadyReport, SplitReport, sheet_options};

/// Removes a temporary work directory on drop (whether the step finishes, fails, or is cancelled).
pub(crate) struct WorkDirGuard(pub PathBuf);

impl Drop for WorkDirGuard {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

pub async fn run(
    step: Step,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let r = Resolved::new(s);
    match step {
        Step::Picture => picture(&r, lib, asset, s, opts, on, cancel).await,
        Step::Cutout => cutout(&r, lib, asset, opts.whole_picture, on, cancel).await,
        Step::Back => back(&r, lib, asset, s, opts, on, cancel).await,
        Step::Model => model(&r, lib, asset, s, opts, on, cancel).await,
        Step::Split => sheet::split(lib, asset, opts, on, cancel).await,
        Step::Finished => finished(&r, lib, asset, s, opts, on, cancel).await,
        Step::GameReady => game_ready(&r, lib, asset, s, opts, on, cancel).await,
        Step::Rig => rig(&r, lib, asset, opts.any_shape, opts.body, opts.rig_from, on, cancel).await,
        Step::Animate => animate(&r, lib, asset, opts, on, cancel).await,
        Step::Music => anyhow::bail!("music is made in the Music studio (artlab music generate)"),
        Step::Video => anyhow::bail!("videos are made in the Video studio (artlab video generate)"),
    }
}

fn input(lib: &Library, asset: &Asset, step: Step) -> Result<PathBuf> {
    let rel = asset.current(step).ok_or_else(|| anyhow!("{} needs a {} first", "This step", step.label().to_lowercase()))?;
    let abs = lib.abs(asset, rel);
    ensure!(abs.exists(), "{} is missing: {}", step.label(), abs.display());
    Ok(abs)
}

fn log_path(lib: &Library, asset: &Asset, rel: &Path) -> PathBuf {
    let name = rel.file_stem().or(rel.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "run".into());
    lib.dir(&asset.id).join("logs").join(format!("{name}.log"))
}

fn ready(path: &Path, what: &str) -> Result<()> {
    ensure!(path.is_file(), "{what} is missing ({} not found). {}", path.display(), artlab_engines::catalog::ENGINES_GONE);
    Ok(())
}

fn weights_ready(set: &artlab_engines::catalog::WeightSet, models_dir: &Path) -> Result<()> {
    let missing = set.missing(models_dir);
    ensure!(missing.is_empty(), "{} is not downloaded yet (missing {}). Open Setup to download it.", set.label, missing.join(", "));
    Ok(())
}

/// Run one engine invocation, feeding its lines to `parse` and failing with its last words.
async fn engine(
    inv: &Invocation,
    log: &Path,
    cancel: &CancellationToken,
    what: &str,
    mut parse: impl FnMut(&str) -> Control,
) -> Result<()> {
    let out = process::run(inv, log, cancel, &mut parse).await?;
    if !out.success() {
        let why = out.last_line.unwrap_or_else(|| "it printed nothing".into());
        bail!(
            "{what} stopped (exit {}): {why}. Full log: {}",
            out.code.map(|c| c.to_string()).unwrap_or_else(|| "signal".into()),
            log.display()
        );
    }
    Ok(())
}

fn scaled(on: On<'_>, lo: f32, hi: f32) -> impl FnMut(Progress) + Send + '_ {
    move |mut p: Progress| {
        p.fraction = p.fraction.map(|f| lo + (hi - lo) * f);
        on(p)
    }
}

async fn picture(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let rel = lib.next_version_path(asset, Step::Picture, ".png");
    let out = lib.abs(asset, &rel);
    let log = log_path(lib, asset, &rel);
    if let Some(factor) = opts.upscale {
        let src = input(lib, asset, Step::Picture)?;
        return upscale(r, lib, asset, factor, &src, &rel, &log, on, cancel).await;
    }
    if let Some(job) = &opts.brush {
        let ed = Editor::new(r, s)?;
        let src = match &job.source {
            Some(p) => {
                ensure!(p.is_file(), "The picture to edit is missing: {}", p.display());
                p.clone()
            }
            None => input(lib, asset, Step::Picture)?,
        };
        let seed = opts.seed.unwrap_or(asset.seed);
        let settings = brush_picture(&ed, r, lib, asset, &src, job, seed, &out, &log, on, cancel).await?;
        let mut rec = Record::new(
            "picture",
            "stable-diffusion.cpp sd-cli (brush)",
            FileRef::of(&out)?,
            &[ed.component(), "stable-diffusion.cpp"],
            settings,
        );
        rec.engine_version = Some(SD_VULKAN.version.into());
        rec.models = ed.models();
        rec.inherit_licences(&src);
        rec.inputs.push(FileRef::of(&src)?);
        rec.write()?;
        return Ok(rel);
    }
    ensure!(!asset.prompt.trim().is_empty(), "This asset has no description to draw from.");
    let drawer = Editor::picture(r, s, opts.picture_model, asset.want == Want::Picture)?;
    let tw = opts.picture.clone().unwrap_or_default();
    let has_style = !tw.style_refs.is_empty() || !tw.style_description.trim().is_empty();
    let work = if has_style && drawer.is_qwen() && !tw.style_refs.is_empty() { Some(work_dir(lib, asset)?) } else { None };
    let (extra_references, ref_image_pixels) = if let Some(wdir) = &work {
        let upright = artlab_geo::picture::upright_all(&tw.style_refs, wdir, "pic-style-ref")?;
        let cap = match tw.style_follow {
            image_studio::StyleFollow::Strong => image_studio::STYLE_STRONG_REF_PIXELS,
            image_studio::StyleFollow::Balanced => image_studio::STYLE_BALANCED_REF_PIXELS,
            image_studio::StyleFollow::Subtle => image_studio::STYLE_SUBTLE_REF_PIXELS,
        };
        let per = (image_studio::COMPOSE_REF_PIXELS / upright.len().max(1) as u64).min(cap) as u32;
        (upright, per)
    } else {
        (Vec::new(), 0)
    };
    let prompt = if has_style {
        if drawer.is_qwen() {
            image_studio::style_prompt(&asset.prompt, &tw.style_description, extra_references.len(), tw.style_follow)
        } else {
            image_studio::style_prompt(&asset.prompt, &tw.style_description, 0, tw.style_follow)
        }
    } else {
        asset.prompt.clone()
    };
    let negative_prompt = image_studio::merge_negative(tw.negative.as_deref().unwrap_or(""), &tw.style_negative);
    let req = PictureRequest {
        prompt,
        negative_prompt,
        width: tw.width.unwrap_or(drawer.width),
        height: tw.height.unwrap_or(drawer.height),
        steps: tw.steps.unwrap_or(drawer.steps),
        cfg_scale: tw.cfg_scale.unwrap_or(drawer.cfg_scale),
        sampler: tw.sampler.clone().unwrap_or_else(|| drawer.sampler.clone()),
        seed: opts.seed.unwrap_or(asset.seed),
        output: out.clone(),
        extra_references,
        ref_image_pixels,
        model: drawer.model.clone(),
        ..Default::default()
    }
    .cleaned();
    if drawer.is_qwen() {
        on(Progress::new("Loading Qwen-Image 2.1", Some(0.0)));
    }
    run_sd(r, &req, &log, on, cancel).await?;

    let mut settings = serde_json::json!({
        "prompt": req.prompt, "width": req.width, "height": req.height, "steps": req.steps,
        "cfg_scale": req.cfg_scale, "sampler": req.sampler, "seed": req.seed, "description": asset.description,
        "negative_prompt": req.negative_prompt,
        "typed_negative": tw.negative.as_deref().unwrap_or("").trim(),
        "picture_model": drawer.name(), "fallback": drawer.fallback,
    });
    if has_style {
        if let Some(id) = &tw.style_id {
            settings["style_id"] = id.clone().into();
        }
        if !tw.style_name.trim().is_empty() {
            settings["style_name"] = tw.style_name.clone().into();
        }
        settings["style_follow"] = tw.style_follow.key().into();
    }
    let mut rec =
        Record::new("picture", "stable-diffusion.cpp sd-cli", FileRef::of(&out)?, &[drawer.component(), "stable-diffusion.cpp"], settings);
    rec.engine_version = Some(SD_VULKAN.version.into());
    let used_vision = !req.extra_references.is_empty();
    rec.models = drawer.models().into_iter().filter(|m| used_vision || m.role != "vision projector").collect();
    if used_vision {
        for p in &tw.style_refs {
            rec.inherit_licences(p);
            rec.inputs.push(FileRef::of(p)?);
        }
    }
    rec.write()?;
    Ok(rel)
}

/// The current picture enlarged `factor` (2 or 4) times with Real-ESRGAN x4plus (sd-cli's upscale mode); ×2 is
/// the ×4 result halved with Lanczos. A transparent background is carried over (docs/studio-ui.md).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn upscale(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    factor: u32,
    src: &Path,
    rel: &Path,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    use artlab_engines::catalog::REALESRGAN;
    ensure!(matches!(factor, 2 | 4), "Pictures are enlarged 2 or 4 times");
    ready(&r.sd_cli, SD_VULKAN.label)?;
    weights_ready(&REALESRGAN, &r.models_dir)?;
    let out = lib.abs(asset, rel);
    let pic = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?.to_rgba8();
    let (w, h) = pic.dimensions();
    ensure!(w.max(h) * factor <= 8192, "{w}×{h} enlarged {factor} times is over 8192 pixels; pick ×2 or a smaller picture");
    let has_alpha = pic.pixels().any(|p| p.0[3] < 255);
    // The upscaler reads RGB: a cut-out goes in on grey and gets its alpha back afterwards.
    let work = work_dir(lib, asset)?;
    let flat = work.join("upscale-in.png");
    if has_alpha {
        artlab_geo::brush::on_grey(&pic, artlab_geo::brush::BACKDROP_GREY).save(&flat)?;
    } else {
        image::DynamicImage::ImageRgba8(pic.clone()).to_rgb8().save(&flat)?;
    }
    let up = work.join("upscale-out.png");
    std::fs::remove_file(&up).ok();
    on(Progress::new("Enlarging the picture (Real-ESRGAN)", Some(0.1)));
    let model = REALESRGAN.file(&r.models_dir, REALESRGAN.files[0].name);
    engine(&sd::upscale_command(r, &model, &flat, &up), log, cancel, "The upscaler", |_| Control::Continue).await?;
    ensure!(up.is_file(), "The upscaler finished without writing {}", up.display());
    let (tw, th) = (w * factor, h * factor);
    let mut rgba = artlab_geo::picture::open(&up)?.to_rgba8();
    if rgba.dimensions() != (tw, th) {
        rgba = image::imageops::resize(&rgba, tw, th, image::imageops::FilterType::Lanczos3);
    }
    if has_alpha {
        let alpha = image::imageops::resize(&pic, tw, th, image::imageops::FilterType::Lanczos3);
        for (p, a) in rgba.pixels_mut().zip(alpha.pixels()) {
            p.0[3] = a.0[3];
        }
    }
    rgba.save(&out)?;
    on(Progress::new("Done", Some(1.0)));
    let mut rec = Record::new(
        "picture",
        "stable-diffusion.cpp sd-cli (upscale, Real-ESRGAN x4plus)",
        FileRef::of(&out)?,
        &["real-esrgan", "stable-diffusion.cpp"],
        serde_json::json!({ "tool": "upscale", "mode": "upscale", "factor": factor, "width": tw, "height": th, "from": [w, h], "to": [tw, th], "alpha_kept": has_alpha }),
    );
    rec.engine_version = Some(SD_VULKAN.version.into());
    rec.models = REALESRGAN
        .files
        .iter()
        .map(|f| ModelFile { role: "upscaler".into(), file: f.name.into(), sha256: Some(f.sha256.into()) })
        .collect();
    rec.inherit_licences(src);
    rec.inputs.push(FileRef::of(src)?);
    rec.write()?;
    Ok(rel.to_path_buf())
}

/// Run sd-cli for one picture request, with progress, stopping it if it comes up on the CPU.
async fn run_sd(r: &Resolved, req: &PictureRequest, log: &Path, on: On<'_>, cancel: &CancellationToken) -> Result<()> {
    on(Progress::new("Starting", Some(0.0)));
    let mut watch = BackendWatch::default();
    let mut progress = sd::ProgressParser::default();
    engine(&sd::picture_command(r, req), log, cancel, "The picture engine", |line| {
        if watch.feed(line) {
            return Control::Abort(sd::NO_GPU_HELP.into());
        }
        if let Some(p) = progress.feed(line) {
            on(p);
        }
        Control::Continue
    })
    .await?;
    ensure!(req.output.is_file(), "The picture engine finished without writing {}", req.output.display());
    Ok(())
}

/// The model that draws the picture or the edits (back, sides, straight front, brush; docs/images-for-3d.md#the-picture-models):
/// Qwen-Image 2.1 when the settings (or the run) ask for it and its files are found, else FLUX.2 klein.
struct Editor {
    model: sd::PictureModel,
    steps: u32,
    cfg_scale: f32,
    sampler: String,
    /// The picture size from the settings.
    width: u32,
    height: u32,
    /// Why Qwen-Image 2.1 wasn't used although the settings ask for it.
    fallback: Option<String>,
}

impl Editor {
    /// The edit model from the settings.
    fn new(r: &Resolved, s: &Settings) -> Result<Self> {
        let q = r.recipe(artlab_core::settings::SetModel::QwenImage).standard;
        let qwen = (q.edit_steps.unwrap_or(s.edit.qwen_steps), q.guidance.unwrap_or(s.edit.qwen_cfg_scale));
        Self::choose(r, s, s.edit.model, s.picture.picture_only_steps, qwen)
    }

    /// The model that draws the picture from its description: `model`, else the settings' choice
    /// (docs/images-for-3d.md#wording). FLUX.2 klein takes fewer steps when the picture only feeds a 3D build.
    fn picture(r: &Resolved, s: &Settings, model: Option<ImageModel>, picture_only: bool) -> Result<Self> {
        let p = &s.picture;
        let klein_steps = if picture_only { p.picture_only_steps } else { p.steps };
        // Qwen-Image 2.1 draws with the Image studio's set in use (docs/setup-and-models.md#model-sets).
        let q = r.recipe(artlab_core::settings::SetModel::QwenImage).standard;
        let qwen = (q.run_steps().unwrap_or(p.qwen_steps), q.guidance.unwrap_or(p.qwen_cfg_scale));
        Self::choose(r, s, model.unwrap_or(p.model), klein_steps, qwen)
    }

    fn choose(r: &Resolved, s: &Settings, want: ImageModel, klein_steps: u32, (qwen_steps, qwen_cfg): (u32, f32)) -> Result<Self> {
        ready(&r.sd_cli, SD_VULKAN.label)?;
        let p = &s.picture;
        let klein = |fallback| -> Result<Self> {
            // Files of the person's own in place of the download's count (docs/setup-and-models.md#model-sets).
            let own = |n: &str| r.model_files.get(&artlab_engines::catalog::own_key(FLUX2_KLEIN.id, n)).is_some_and(|p| p.is_file());
            let missing: Vec<&str> = FLUX2_KLEIN.missing(&r.models_dir).into_iter().filter(|n| !own(n)).collect();
            ensure!(
                missing.is_empty(),
                "{} is not downloaded yet (missing {}). Open Setup to download it.",
                FLUX2_KLEIN.label,
                missing.join(", ")
            );
            Ok(Self {
                model: sd::PictureModel::Flux2Klein,
                steps: klein_steps,
                cfg_scale: p.cfg_scale,
                sampler: p.sampler.clone(),
                width: p.width,
                height: p.height,
                fallback,
            })
        };
        match want {
            ImageModel::Flux2Klein => klein(None),
            ImageModel::QwenImage21 => match r.qwen_image() {
                Ok(q) => Ok(Self {
                    model: sd::PictureModel::QwenImage21(q),
                    steps: qwen_steps,
                    cfg_scale: qwen_cfg,
                    sampler: "euler".into(),
                    width: p.width,
                    height: p.height,
                    fallback: None,
                }),
                Err(missing) => {
                    let why = format!("Qwen-Image 2.1 not found ({}), drawn with FLUX.2 klein", missing.join("; "));
                    tracing::warn!("{why}");
                    klein(Some(why))
                }
            },
        }
    }

    fn is_qwen(&self) -> bool {
        matches!(self.model, sd::PictureModel::QwenImage21(_))
    }

    fn name(&self) -> &'static str {
        if self.is_qwen() { ImageModel::QwenImage21.label() } else { ImageModel::Flux2Klein.label() }
    }

    /// The provenance key of the model.
    fn component(&self) -> &'static str {
        if self.is_qwen() { "qwen-image-2.1" } else { "flux2-klein-4b" }
    }

    /// An edit of `reference` at `width`×`height`.
    fn request(&self, prompt: String, reference: PathBuf, seed: u64, output: PathBuf, width: u32, height: u32) -> PictureRequest {
        PictureRequest {
            prompt,
            width,
            height,
            steps: self.steps,
            cfg_scale: self.cfg_scale,
            sampler: self.sampler.clone(),
            seed,
            output,
            reference: Some(reference),
            model: self.model.clone(),
            ..Default::default()
        }
        .cleaned()
    }

    /// What goes into a record's settings: which model, and why not the one asked for.
    fn settings(&self) -> serde_json::Value {
        serde_json::json!({ "edit_model": self.name(), "steps": self.steps, "cfg_scale": self.cfg_scale, "fallback": self.fallback })
    }

    fn models(&self) -> Vec<ModelFile> {
        match &self.model {
            // Often the person's own files: not hashed here (14 GB per edit would be slow).
            sd::PictureModel::QwenImage21(q) => ["diffusion model", "vae", "text encoder", "vision projector"]
                .iter()
                .zip(q.all())
                .map(|(role, p)| ModelFile { role: (*role).into(), file: p.display().to_string(), sha256: None })
                .collect(),
            sd::PictureModel::Flux2Klein => FLUX2_KLEIN
                .files
                .iter()
                .map(|f| ModelFile { role: f.name.into(), file: f.name.into(), sha256: Some(f.sha256.into()) })
                .collect(),
        }
    }
}

fn work_dir(lib: &Library, asset: &Asset) -> Result<PathBuf> {
    let work = lib.dir(&asset.id).join(".work");
    std::fs::create_dir_all(&work)?;
    Ok(work)
}

/// Repaint the stroked area of `src` as `job` says (docs/images-for-3d.md#the-brush) and write the result to `out`:
/// the edit model redraws the grown stroke from a guide with that area blanked, then only the
/// stroke (feathered) is pasted back onto the original. Returns the settings for provenance.
#[allow(clippy::too_many_arguments)]
async fn brush_picture(
    ed: &Editor,
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    src: &Path,
    job: &crate::BrushJob,
    seed: u64,
    out: &Path,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<serde_json::Value> {
    use artlab_geo::brush;
    ensure!(!job.instruction.trim().is_empty(), "Say what should be in the painted area.");
    let work = work_dir(lib, asset)?;
    let original = brush::opaque(&artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?);
    let (w, h) = original.dimensions();
    // The engine draws at a size it accepts; the result is scaled back when it is pasted.
    let (ww, wh) = (sd::clean_size(w), sd::clean_size(h));
    if job.whole {
        // An edit of the whole picture: the edit model reads it and draws it again with the change (docs/studio-ui.md).
        let drawn = work.join("edit-drawn.png");
        std::fs::remove_file(&drawn).ok();
        let req = ed.request(job.instruction.trim().to_string(), src.to_path_buf(), seed, drawn.clone(), ww, wh);
        run_sd(r, &req, log, on, cancel).await?;
        let made = artlab_geo::picture::open(&drawn)?.to_rgb8();
        image::imageops::resize(&made, w, h, image::imageops::FilterType::Lanczos3).save(out)?;
        return Ok(serde_json::json!({
            "mode": "edit", "instruction": job.instruction, "prompt": req.prompt, "steps": req.steps, "seed": seed,
            "edit_model": ed.name(), "cfg_scale": req.cfg_scale, "fallback": ed.fallback,
        }));
    }
    let stroke =
        artlab_geo::picture::open(&job.stroke).with_context(|| format!("reading the brush stroke {}", job.stroke.display()))?.to_luma8();
    let grown = brush::grown_mask(&stroke, ww, wh);
    ensure!(grown.pixels().any(|p| p.0[0] > 0), "Paint over the part to change first.");
    let init_img = image::imageops::resize(&original, ww, wh, image::imageops::FilterType::Lanczos3);
    let (init, mask, guide, drawn) =
        (work.join("brush-init.png"), work.join("brush-mask.png"), work.join("brush-guide.png"), work.join("brush-drawn.png"));
    init_img.save(&init)?;
    grown.save(&mask)?;
    brush::guide(&init_img, &grown).save(&guide)?;
    std::fs::remove_file(&drawn).ok();
    let req = PictureRequest {
        // FLUX.2 klein is distilled (8 steps); Qwen-Image 2.1 takes its own step count.
        steps: if ed.is_qwen() { ed.steps } else { brush::STEPS },
        init: Some(init),
        mask: Some(mask),
        strength: job.strength.map(|v| v.clamp(0.05, 1.0)).unwrap_or(brush::STRENGTH),
        ..ed.request(brush::prompt(&job.instruction), guide, seed, drawn.clone(), ww, wh)
    }
    .cleaned();
    run_sd(r, &req, log, on, cancel).await?;
    let paste = brush::feathered(&brush::grown_mask(&stroke, w, h));
    let made = artlab_geo::picture::open(&drawn)?.to_rgb8();
    brush::blend_in(&original, &made, &paste).save(out)?;
    Ok(serde_json::json!({
        "mode": "brush", "instruction": job.instruction, "prompt": req.prompt, "steps": req.steps, "strength": req.strength,
        "seed": seed, "grow_px": brush::GROW_PX, "feather_px": brush::FEATHER_PX, "guide_grey": brush::GUIDE_GREY,
        "edit_model": ed.name(), "cfg_scale": req.cfg_scale, "fallback": ed.fallback,
    }))
}

/// Cut `src` out with BEN3 (docs/images-for-3d.md#cut-out; or keep its own alpha when it already has one) into `out`.
/// Returns the engine name for provenance.
#[allow(clippy::too_many_arguments)]
async fn cut_out(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    src: &Path,
    out: &Path,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<&'static str> {
    let img = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?;
    // The engine reads only PNG and JPEG (stb_image) and ignores EXIF orientation; WebP and others, and sideways
    // photos (pictures imported before they were converted on import) go in as an upright PNG copy.
    let readable = matches!(src.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(), Some("png" | "jpg" | "jpeg"))
        && !artlab_geo::picture::needs_turning(src);
    if artlab_geo::matte::is_cut_out(&img) {
        // Already cut out: keep its own alpha, exactly.
        if src.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) && !artlab_geo::picture::needs_turning(src) {
            std::fs::copy(src, out)?;
        } else {
            img.save_with_format(out, image::ImageFormat::Png)?;
        }
        on(Progress::new("Already cut out", Some(1.0)));
        return Ok("none (picture was already cut out)");
    }
    ready(&r.trellis_cli, PIXAL3D_VK.label)?;
    weights_ready(&BEN3, &r.models_dir)?;
    let ben3_missing = artlab_engines::ben3::missing_gguf(&r.models_dir);
    ensure!(ben3_missing.is_empty(), "{} is not converted yet. Open Setup to finish its install.", BEN3.label);
    let work = work_dir(lib, asset)?;
    let stub = work.join(format!("{}.glb", step_key(Step::Cutout)));
    let made = pixal3d::cutout_output(&stub);
    std::fs::remove_file(&made).ok();
    let src = if readable {
        src.to_path_buf()
    } else {
        let png = work.join(format!("{}-source.png", step_key(Step::Cutout)));
        img.save_with_format(&png, image::ImageFormat::Png)?;
        png
    };
    on(Progress::new("Cutting out", Some(0.1)));
    engine(&pixal3d::cutout_command(r, &src, &stub), log, cancel, "Background removal", |line| {
        if pixal3d::is_no_gpu(line) {
            return Control::Abort("pixal3d.cpp found no usable GPU (Vulkan). Check `vulkaninfo --summary`.".into());
        }
        Control::Continue
    })
    .await?;
    ensure!(made.is_file(), "Background removal finished without writing {}", made.display());
    std::fs::rename(&made, out)?;
    Ok("pixal3d.cpp trellis-cli --bg-only (BEN3)")
}

async fn cutout(r: &Resolved, lib: &Library, asset: &Asset, whole: bool, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let src = input(lib, asset, Step::Picture)?;
    let rel = lib.next_version_path(asset, Step::Cutout, ".png");
    let out = lib.abs(asset, &rel);
    let (engine_name, keys): (_, &[&str]) = if whole {
        let img = artlab_geo::picture::open(&src).with_context(|| format!("reading {}", src.display()))?;
        artlab_geo::matte::whole_picture(&img).save_with_format(&out, image::ImageFormat::Png)?;
        on(Progress::new("Whole picture kept", Some(1.0)));
        ("none (whole picture kept)", &[])
    } else {
        let name = cut_out(r, lib, asset, &src, &out, &log_path(lib, asset, &rel), on, cancel).await?;
        // A picture that was already cut out keeps its own alpha: no engine ran.
        (name, if name.starts_with("none") { &[] } else { &["ben3", "pixal3d.cpp"] })
    };
    let mut rec = Record::new("cutout", engine_name, FileRef::of(&out)?, keys, serde_json::json!({ "whole_picture": whole }));
    rec.inputs.push(FileRef::of(&src)?);
    rec.inherit_licences(&src);
    rec.write()?;
    Ok(rel)
}

/// The drawn picture a back cut-out came from (`back-2.png` → `back-2-drawn.png`).
pub fn back_drawn(back: &Path) -> PathBuf {
    let stem = back.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    back.with_file_name(format!("{stem}-drawn.png"))
}

/// A side view drawn with a back picture, as a cut-out (`back-2.png` → `back-2-left.png`); the
/// picture as drawn is its [`back_drawn`].
pub fn side_view(back: &Path, side: Side) -> PathBuf {
    let stem = back.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    back.with_file_name(format!("{stem}-{}.png", side.name()))
}

/// A straight front drawn with a back picture, as a cut-out (`back-2.png` → `back-2-front.png`).
pub fn front_view(back: &Path) -> PathBuf {
    let stem = back.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    back.with_file_name(format!("{stem}-front.png"))
}

/// The front the back and sides beside `back` were drawn from: the drawn front when it was used,
/// else the asset's cut-out (`picture`).
pub fn front_in_use(back: &Path, picture: &Path) -> PathBuf {
    let drawn = front_view(back);
    match SidesReport::beside(back).and_then(|r| r.front) {
        Some(f) if f.used_drawn && drawn.is_file() => drawn,
        _ => picture.to_path_buf(),
    }
}

fn sides_json(back: &Path) -> PathBuf {
    let stem = back.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    back.with_file_name(format!("{stem}-sides.json"))
}

/// How the side views of a back picture were chosen (`back-2-sides.json`).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SidesReport {
    pub sides: Vec<SideReport>,
    /// Which front the back and sides were drawn from (absent in older reports: the picture).
    #[serde(default)]
    pub front: Option<FrontReport>,
}

/// The straight front (docs/four-views.md).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FrontReport {
    /// The drawn front ([`front_view`]) is the front; else the asset's own picture.
    pub used_drawn: bool,
    /// How well the picture's outline matched the drawn front's (None: no front drawn).
    pub agreement: Option<f64>,
    pub seed: Option<u64>,
    /// Chosen with "Use my picture" / "Use the drawn front" rather than by the outline.
    #[serde(default)]
    pub by_hand: bool,
    /// The drawn front is a T-pose (characters, docs/four-views.md#why-a-t-pose); then it is used whatever the outline says.
    #[serde(default)]
    pub t_pose: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SideReport {
    pub side: Side,
    pub seed: u64,
    /// Drawings made to get this one (the best of them was kept).
    pub tries: u32,
    /// `views::facing_left`, signed so that positive means "faces the way this side should".
    /// Near 0 the colours can't tell; below 0 it probably faces the wrong way.
    pub facing: f64,
    /// Flipped by hand (Mirror) after drawing.
    #[serde(default)]
    pub mirrored: bool,
    /// Every drawing made, kept beside the version as [`side_try`] (absent in older reports).
    #[serde(default)]
    pub kept: Vec<SideTry>,
    /// Which of `kept` is the side in use (1-based); None: the first that faced right, or the best.
    #[serde(default)]
    pub chosen: Option<u32>,
    /// The side is a picture of the person's own ("use my own picture"), not a drawing.
    #[serde(default)]
    pub own: bool,
}

/// One drawing of a side (docs/four-views.md).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SideTry {
    /// 1-based, as in the file name.
    pub n: u32,
    pub seed: u64,
    /// Signed like [`SideReport::facing`].
    pub facing: f64,
}

impl SidesReport {
    pub fn beside(back: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(sides_json(back)).ok()?).ok()
    }
    pub fn get(&self, side: Side) -> Option<&SideReport> {
        self.sides.iter().find(|s| s.side == side)
    }
    fn set(&mut self, rep: SideReport) {
        self.sides.retain(|s| s.side != rep.side);
        self.sides.push(rep);
        self.sides.sort_by_key(|s| s.side.azimuth());
    }
    fn write(&self, back: &Path) -> Result<()> {
        Ok(std::fs::write(sides_json(back), serde_json::to_string_pretty(self)?)?)
    }
}

/// A drawn side that faces the wrong way, flipped in place (both the cut-out and the picture as drawn).
pub fn mirror_side(back: &Path, side: Side) -> Result<()> {
    let cut = side_view(back, side);
    for p in [cut.clone(), back_drawn(&cut)] {
        if p.is_file() {
            let img = artlab_geo::picture::open(&p).with_context(|| format!("reading {}", p.display()))?;
            img.fliph().save(&p)?;
        }
    }
    let mut rep = SidesReport::beside(back).unwrap_or_default();
    if let Some(s) = rep.sides.iter_mut().find(|s| s.side == side) {
        s.mirrored = !s.mirrored;
        s.facing = -s.facing;
    }
    rep.write(back)
}

/// Try `n` of a side drawn with `back`, as a cut-out (`back-2.png` → `back-2-left-try2.png`); the picture as
/// drawn is its [`back_drawn`].
pub fn side_try(back: &Path, side: Side, n: u32) -> PathBuf {
    let stem = back.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    back.with_file_name(format!("{stem}-{}-try{n}.png", side.name()))
}

/// Use try `n` for a side instead of the one picked when drawing (in place, like [`mirror_side`]).
pub fn use_side_try(back: &Path, side: Side, n: u32) -> Result<()> {
    let mut rep = SidesReport::beside(back).context("this version has no record of its sides")?;
    let s = rep.sides.iter_mut().find(|s| s.side == side).context("this side wasn't drawn")?;
    let t = s.kept.iter().find(|t| t.n == n).cloned().with_context(|| format!("try {n} wasn't kept"))?;
    let cut = side_try(back, side, n);
    ensure!(cut.is_file(), "{} is missing", cut.display());
    std::fs::copy(&cut, side_view(back, side))?;
    std::fs::copy(back_drawn(&cut), back_drawn(&side_view(back, side))).ok();
    (s.seed, s.facing, s.mirrored, s.chosen, s.own) = (t.seed, t.facing, false, Some(n), false);
    rep.write(back)
}

/// Carry a side and its kept tries from the version `from` to the version `to`.
fn carry_side(from: &Path, to: &Path, side: Side, rep: Option<&SideReport>) -> Result<()> {
    std::fs::copy(side_view(from, side), side_view(to, side))?;
    std::fs::copy(back_drawn(&side_view(from, side)), back_drawn(&side_view(to, side))).ok();
    for t in rep.map(|r| r.kept.as_slice()).unwrap_or_default() {
        std::fs::copy(side_try(from, side, t.n), side_try(to, side, t.n)).ok();
        std::fs::copy(back_drawn(&side_try(from, side, t.n)), back_drawn(&side_try(to, side, t.n))).ok();
    }
    Ok(())
}

/// `facing` at which a drawn side is taken without drawing another (docs/four-views.md: right-facing
/// sides measured 0.08–0.52, the confidently wrong ones up to 0.18).
const SIDE_CLEARLY_RIGHT: f64 = 0.25;
/// Below this (either way) the colours can't tell which way a side faces: front and back look
/// alike (a black sandal 0.003–0.01, a chest ±0.03), so drawing again can't decide anything.
const SIDE_UNDECIDED: f64 = 0.05;

/// Draw one side from the front cut-out (docs/four-views.md) and keep it beside `back` as
/// [`side_view`]. Several seeds are tried; each drawing is cut out, put at the front's height and
/// checked for the way it faces against the front and back pictures' colours.
#[allow(clippy::too_many_arguments)]
async fn draw_side(
    ed: &Editor,
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    front: &Path,
    back: &Path,
    side: Side,
    seed: u64,
    tweaks: &crate::ViewTweaks,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<SideReport> {
    let work = work_dir(lib, asset)?;
    let tries_wanted = tweaks.tries.clamp(1, 6) as u64;
    let wording = tweaks.side_wording.as_deref().unwrap_or(artlab_core::recipes::SIDE_PROMPT);
    let reference = work.join("side-reference.png");
    let front_cut = artlab_geo::picture::open(front).with_context(|| format!("reading {}", front.display()))?.to_rgba8();
    artlab_geo::brush::on_grey(&front_cut, artlab_geo::brush::BACKDROP_GREY).save(&reference)?;
    let staged = artlab_geo::views::stage_front(&front_cut)?;
    let back_cut = artlab_geo::picture::open(back).with_context(|| format!("reading {}", back.display()))?.to_rgba8();
    let back_placed = artlab_geo::views::place_back(&back_cut, &staged)?;
    let sign = if side == Side::Left { 1.0 } else { -1.0 };
    let mut best: Option<(f64, u64, PathBuf, PathBuf, u32)> = None;
    let mut first = None;
    let mut tries = 0;
    let mut kept = Vec::new();
    for t in 0..tries_wanted {
        check(cancel)?;
        tries += 1;
        let (lo, hi) = (t as f32 / tries_wanted as f32, (t + 1) as f32 / tries_wanted as f32);
        let cut = side_try(back, side, t as u32 + 1);
        let drawn = back_drawn(&cut);
        let req = ed.request(
            artlab_core::recipes::side_prompt_from(wording, side == Side::Left),
            reference.clone(),
            seed + t,
            drawn.clone(),
            ed.width,
            ed.height,
        );
        {
            let mut part = scaled(on, lo, lo + (hi - lo) * 0.8);
            let mut named = |mut p: Progress| {
                // The engine's own phase stays visible: a Qwen-Image 2.1 side takes minutes.
                let engine = p.phase.to_lowercase();
                p.phase = if t == 0 {
                    format!("Drawing the {} side: {engine}", side.name())
                } else {
                    format!("Drawing the {} side again (try {} of {tries_wanted}): {engine}", side.name(), t + 1)
                };
                part(p)
            };
            run_sd(r, &req, log, &mut named, cancel).await?;
        }
        cut_out(r, lib, asset, &drawn, &cut, log, &mut scaled(on, lo + (hi - lo) * 0.8, hi), cancel).await?;
        let placed = artlab_geo::views::place_side(&artlab_geo::picture::open(&cut)?.to_rgba8(), &staged, &back_placed)?;
        let facing = sign * cpu(|| artlab_geo::views::facing_left(&placed, &staged, &back_placed));
        let n = t as u32 + 1;
        kept.push(SideTry { n, seed: seed + t, facing });
        if first.is_none() {
            first = Some((facing, seed + t, drawn.clone(), cut.clone(), n));
        }
        if best.as_ref().is_none_or(|b| facing > b.0) {
            best = Some((facing, seed + t, drawn, cut, n));
        }
        // With "keep the try that faces right" off, every try is drawn and the person picks.
        if tweaks.keep_facing && (facing >= SIDE_CLEARLY_RIGHT || (t == 0 && facing.abs() < SIDE_UNDECIDED)) {
            break;
        }
    }
    let pick = if tweaks.keep_facing { best } else { first };
    let (facing, seed, drawn, cut, n) = pick.context("no side was drawn")?;
    let out = side_view(back, side);
    std::fs::copy(&cut, &out)?;
    std::fs::copy(&drawn, back_drawn(&out))?;
    on(Progress::new(format!("The {} side is drawn", side.name()), Some(1.0)));
    Ok(SideReport { side, seed, tries, facing, mirrored: false, kept, chosen: Some(n), own: false })
}

/// Draw a straight front at eye level from the picture (docs/four-views.md), in a T-pose when `t_pose`
/// (characters, docs/four-views.md#why-a-t-pose), into [`front_view`] of `back` (and its picture as drawn) and say how
/// well the picture's outline matches it.
#[allow(clippy::too_many_arguments)]
async fn draw_front(
    ed: &Editor,
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    picture: &Path,
    back: &Path,
    t_pose: bool,
    seed: u64,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<f64> {
    let reference = work_dir(lib, asset)?.join("front-reference.png");
    let pic = artlab_geo::picture::open(picture).with_context(|| format!("reading {}", picture.display()))?.to_rgba8();
    artlab_geo::brush::on_grey(&pic, artlab_geo::brush::BACKDROP_GREY).save(&reference)?;
    let out = front_view(back);
    let drawn = back_drawn(&out);
    let prompt = if t_pose { artlab_core::recipes::TPOSE_FRONT_PROMPT } else { artlab_core::recipes::FRONT_PROMPT };
    let req = ed.request(prompt.into(), reference, seed, drawn.clone(), ed.width, ed.height);
    let what = if t_pose { "a front in a T-pose" } else { "a straight front" };
    {
        let mut part = scaled(on, 0.0, 0.8);
        let mut named = |mut p: Progress| {
            p.phase = format!("Drawing {what}: {}", p.phase.to_lowercase());
            part(p)
        };
        run_sd(r, &req, log, &mut named, cancel).await?;
    }
    cut_out(r, lib, asset, &drawn, &out, log, &mut scaled(on, 0.8, 1.0), cancel).await?;
    let staged = artlab_geo::views::stage_front(&pic)?;
    let placed = artlab_geo::views::place_like(&artlab_geo::picture::open(&out)?.to_rgba8(), &staged)?;
    Ok(artlab_geo::views::outline_agreement(&placed, &staged))
}

/// The back picture and both sides (docs/four-views.md, docs/images-for-3d.md#the-picture-models): the edit model draws the subject from
/// behind and from either side, reading the front cut-out laid on grey; each is cut out like the
/// front. With a brush job the current back is repainted instead, and with `opts.side` only that
/// side is drawn again; what isn't redrawn is carried over into the new version.
async fn back(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let ed = Editor::new(r, s)?;
    let rel = lib.next_version_path(asset, Step::Back, ".png");
    let out = lib.abs(asset, &rel);
    let drawn = back_drawn(&out);
    let log = log_path(lib, asset, &rel);
    let picture = input(lib, asset, Step::Cutout)?;
    let old = asset.current(Step::Back).map(|rel| lib.abs(asset, rel)).filter(|p| p.is_file());
    let old_report = old.as_ref().and_then(|o| SidesReport::beside(o));
    let seed = opts.seed.unwrap_or(artlab_core::recipes::BACK_SEED);
    let tweaks = opts.views.clone().unwrap_or_default();
    // A picture of the person's own for one view (docs/four-views.md).
    let own = opts.own_view.clone();
    let own_side = own.as_ref().and_then(|(slot, _)| slot.side());
    let own_back = own.as_ref().filter(|(slot, _)| *slot == crate::ViewSlot::Back).map(|(_, p)| p.clone());
    // Redrawing one side, brushing the back or putting in an own picture keeps the front (and with it the
    // back and sides).
    let carry = opts.side.is_some() || opts.brush.is_some() || own.is_some();
    let front_share = if carry { 0.0 } else { 0.2 };
    // The back takes the next part of the run unless it is carried over.
    let back_share = if opts.side.is_some() || own_side.is_some() { 0.0 } else { 0.25 };

    // 1. The front: the picture, or a straight front drawn from it when the picture isn't one
    //    (docs/four-views.md); for a character always a drawn front in a T-pose (docs/four-views.md#why-a-t-pose), unless the
    //    person picks their own picture. A front drawn before is carried over whenever no new one
    //    is asked for (for "use the drawn front" only when it is the kind this asset needs).
    let t_pose = asset.want == Want::Character;
    let old_front = old.as_ref().map(|o| front_view(o)).filter(|p| p.is_file());
    let carry_old_front = |old_front: &Path| -> Result<()> {
        std::fs::copy(old_front, front_view(&out))?;
        std::fs::copy(back_drawn(old_front), back_drawn(&front_view(&out))).ok();
        Ok(())
    };
    let front_rep = if carry {
        if let Some(f) = &old_front {
            carry_old_front(f)?;
        }
        old_report.as_ref().and_then(|r| r.front.clone())
    } else {
        let old_rep = old_report.as_ref().and_then(|r| r.front.clone());
        let old_t_pose = old_rep.as_ref().is_some_and(|r| r.t_pose);
        let reuse = old_front.as_ref().filter(|_| match opts.front {
            Some(FrontChoice::Mine) => true,
            Some(FrontChoice::Drawn) => opts.seed.is_none() && old_t_pose == t_pose,
            None => false,
        });
        // The last value: whether the drawn front kept in this version is a T-pose.
        let (agreement, front_seed, drawn_t_pose) = if let Some(f) = reuse {
            carry_old_front(f)?;
            (old_rep.as_ref().and_then(|r| r.agreement), old_rep.as_ref().and_then(|r| r.seed), old_t_pose)
        } else if opts.front == Some(FrontChoice::Mine) {
            (None, None, false)
        } else {
            let part = &mut scaled(on, 0.0, front_share);
            let a = draw_front(&ed, r, lib, asset, &picture, &out, t_pose, seed, &log, part, cancel).await?;
            (Some(a), Some(seed), t_pose)
        };
        let used_drawn = match opts.front {
            Some(FrontChoice::Mine) => false,
            Some(FrontChoice::Drawn) => true,
            // A T-pose front differs from the picture's pose on purpose: used whatever the outline says.
            None => agreement.is_some_and(|a| drawn_t_pose || a < artlab_geo::views::MIN_FRONT_AGREEMENT),
        };
        Some(FrontReport { used_drawn, agreement, seed: front_seed, by_hand: opts.front.is_some(), t_pose: drawn_t_pose })
    };
    let front = match &front_rep {
        Some(f) if f.used_drawn && front_view(&out).is_file() => front_view(&out),
        _ => picture.clone(),
    };

    let (settings, source, engine_name) = if let Some(side) = opts.side.or(own_side) {
        let old = old.clone().context("Draw the back first; a side is changed only beside an existing back")?;
        std::fs::copy(&old, &out)?;
        std::fs::copy(back_drawn(&old), &drawn).ok();
        let how = if own_side.is_some() { "your own picture" } else { "drawn again" };
        let settings = serde_json::json!({ "mode": format!("{} side: {how}, back carried over", side.name()) });
        (settings, old, "carried over")
    } else if let Some(mine) = &own_back {
        // The person's own back picture, cut out like a drawn one.
        artlab_geo::picture::open(mine).with_context(|| format!("reading {}", mine.display()))?.to_rgba8().save(&drawn)?;
        let engine_name = cut_out(r, lib, asset, &drawn, &out, &log, &mut scaled(on, 0.0, back_share), cancel).await?;
        let settings = serde_json::json!({ "mode": "your own back picture, sides carried over",
            "own_picture": mine.file_name().map(|n| n.to_string_lossy().into_owned()) });
        (settings, mine.clone(), engine_name)
    } else {
        let (b0, b1) = (front_share, front_share + back_share);
        let (settings, source) = {
            let mut half = scaled(on, b0, b0 + (b1 - b0) * 0.85);
            if let Some(job) = &opts.brush {
                let old = back_drawn(&input(lib, asset, Step::Back)?);
                ensure!(old.is_file(), "The back picture to repaint is missing: {}", old.display());
                (brush_picture(&ed, r, lib, asset, &old, job, seed, &drawn, &log, &mut half, cancel).await?, old)
            } else {
                let reference = work_dir(lib, asset)?.join("back-reference.png");
                let cut = artlab_geo::picture::open(&front).with_context(|| format!("reading {}", front.display()))?.to_rgba8();
                artlab_geo::brush::on_grey(&cut, artlab_geo::brush::BACKDROP_GREY).save(&reference)?;
                let req = ed.request(artlab_core::recipes::BACK_PROMPT.into(), reference, seed, drawn.clone(), ed.width, ed.height);
                let mut named = |mut p: Progress| {
                    p.phase = format!("Drawing the back: {}", p.phase.to_lowercase());
                    half(p)
                };
                run_sd(r, &req, &log, &mut named, cancel).await?;
                let settings = serde_json::json!({ "mode": "edit (back view)", "prompt": req.prompt, "seed": seed,
                    "width": req.width, "height": req.height, "steps": req.steps, "reference": "front cut-out on grey 236",
                    "front": front.file_name().map(|n| n.to_string_lossy().into_owned()) });
                (settings, front.clone())
            }
        };
        let engine_name = {
            let mut rest = scaled(on, b0 + (b1 - b0) * 0.85, b1);
            cut_out(r, lib, asset, &drawn, &out, &log, &mut rest, cancel).await?
        };
        (settings, source, engine_name)
    };

    // The sides: drawn now, or carried over from the version this one replaces (a brushed back
    // keeps its sides; drawing one side again keeps the other).
    let mut report = SidesReport { front: front_rep, ..Default::default() };
    let mut to_draw = Vec::new();
    for side in Side::BOTH {
        if own_side == Some(side) {
            continue;
        }
        let carried = old.as_ref().filter(|o| side_view(o, side).is_file());
        let keep = match opts.side.or(own_side) {
            Some(only) => only != side,
            None => opts.brush.is_some() || own_back.is_some(),
        };
        if let (true, Some(o)) = (keep, carried) {
            let rep = old_report.as_ref().and_then(|r| r.get(side));
            carry_side(o, &out, side, rep)?;
            if let Some(rep) = rep {
                report.set(rep.clone());
            }
        } else {
            to_draw.push(side);
        }
    }
    if let (Some(side), Some((_, mine))) = (own_side, &own) {
        // The person's own side picture: cut out, and checked for the way it faces like a drawn one.
        let cut = side_view(&out, side);
        artlab_geo::picture::open(mine).with_context(|| format!("reading {}", mine.display()))?.to_rgba8().save(back_drawn(&cut))?;
        cut_out(r, lib, asset, &back_drawn(&cut), &cut, &log, &mut scaled(on, 0.0, 0.9), cancel).await?;
        let staged = artlab_geo::views::stage_front(&artlab_geo::picture::open(&front)?.to_rgba8())?;
        let back_placed = artlab_geo::views::place_back(&artlab_geo::picture::open(&out)?.to_rgba8(), &staged)?;
        let placed = artlab_geo::views::place_side(&artlab_geo::picture::open(&cut)?.to_rgba8(), &staged, &back_placed)?;
        let sign = if side == Side::Left { 1.0 } else { -1.0 };
        let facing = sign * cpu(|| artlab_geo::views::facing_left(&placed, &staged, &back_placed));
        report.set(SideReport { side, seed: 0, tries: 0, facing, mirrored: false, kept: Vec::new(), chosen: None, own: true });
    }
    let n = to_draw.len().max(1) as f32;
    let done = front_share + back_share;
    for (k, side) in to_draw.into_iter().enumerate() {
        let (lo, hi) = (done + (1.0 - done) * k as f32 / n, done + (1.0 - done) * (k + 1) as f32 / n);
        let rep = draw_side(&ed, r, lib, asset, &front, &out, side, seed, &tweaks, &log, &mut scaled(on, lo, hi), cancel).await?;
        report.set(rep);
    }
    report.write(&out)?;

    let mut settings = settings;
    settings["sides"] = serde_json::to_value(&report)?;
    let wording = tweaks.side_wording.as_deref().unwrap_or(artlab_core::recipes::SIDE_PROMPT);
    settings["side_prompt_left"] = serde_json::json!(artlab_core::recipes::side_prompt_from(wording, true));
    settings["side_tries"] = serde_json::json!(tweaks.tries);
    settings["keep_facing"] = serde_json::json!(tweaks.keep_facing);
    settings["front_prompt"] = serde_json::json!(artlab_core::recipes::FRONT_PROMPT);
    settings["editor"] = ed.settings();
    let mut rec = Record::new(
        "back",
        &format!("stable-diffusion.cpp sd-cli (edit) + {engine_name}"),
        FileRef::of(&out)?,
        &[ed.component(), "stable-diffusion.cpp", "ben3", "pixal3d.cpp"],
        settings,
    );
    rec.engine_version = Some(SD_VULKAN.version.into());
    rec.models = ed.models();
    // Views carried over from the version this one replaces may have been drawn by the other model.
    if let Some(o) = old.as_ref().filter(|_| carry || opts.front.is_some()) {
        rec.inherit_licences(o);
    }
    rec.inputs.push(FileRef::of(&source)?);
    if drawn.is_file() {
        rec.inputs.push(FileRef::of(&drawn)?);
    }
    if let Some((_, mine)) = own.as_ref().filter(|(slot, _)| slot.side().is_some()) {
        rec.inputs.push(FileRef::of(mine)?);
    }
    if front != picture {
        rec.inputs.push(FileRef::of(&front)?);
    }
    rec.write()?;
    Ok(rel)
}

/// Whether the Model step builds with VecShape: chosen for this run, or the default where it is installed and builds
/// this (one subject from one picture).
pub(crate) fn builds_with_vecshape(r: &Resolved, s: &Settings, opts: &RunOptions, want: Want, has_back: bool) -> bool {
    match opts.model_engine {
        Some(e) => e == ModelEngine::D3v3,
        // the default only where it is installed: otherwise Pixal3D, as before
        None => {
            s.model.engine == ModelEngine::D3v3
                && !has_back
                && want != Want::Props
                && d3v3_model::engine_ready(r, d3v3_model::Parts::of(s, opts)).is_ok()
        }
    }
}

async fn model(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    if opts.hero {
        return hero::run(r, lib, asset, s, opts, on, cancel).await;
    }
    if opts.refine {
        return refine::run(
            r,
            lib,
            asset,
            s,
            opts.refine_engine.unwrap_or_else(|| refine::engine_or_fallback(r, s.model.refine_engine)),
            opts,
            on,
            cancel,
        )
        .await;
    }
    if opts.texture {
        return texture::run(r, lib, asset, opts, on, cancel).await;
    }
    // VecShape + Direct3D-V3 builds from one picture. Chosen for this run it builds from the cut-out whatever views the
    // asset has; chosen as the default, an asset with a back picture keeps Pixal3D's four-view build (docs/model-and-refine.md#the-chain).
    let has_back = asset.current(Step::Back).is_some_and(|rel| lib.abs(asset, rel).is_file()) && !opts.single_view;
    // It makes one subject: a prop sheet's props come out pushed together into one scene, so sheets stay Pixal3D's.
    let sheet = asset.want == Want::Props;
    if sheet && opts.model_engine == Some(ModelEngine::D3v3) {
        bail!("VecShape builds one subject; a prop sheet is built by Pixal3D (--engine pixal3d)")
    }
    if builds_with_vecshape(r, s, opts, asset.want, has_back) {
        return d3v3_model::run(r, lib, asset, s, opts, on, cancel).await;
    }
    // A shape guidance for this run only.
    let tuned;
    let s = match opts.gss {
        Some(g) => {
            tuned = Settings { model: artlab_core::settings::ModelDefaults { gss: g.clamp(1.0, 20.0), ..s.model.clone() }, ..s.clone() };
            &tuned
        }
        None => s,
    };
    ready(&r.trellis_cli, PIXAL3D_VK.label)?;
    ready(&r.post_replay, PIXAL3D_VK.label)?;
    weights_ready(&PIXAL3D_SV, &r.models_dir)?;
    let picture = input(lib, asset, Step::Cutout)?;
    // An asset with a back picture is built from four views (docs/four-views.md): the front, the back and
    // both sides, all drawn from the front picture. The front is a straight front drawn from the
    // picture when the picture isn't one (docs/four-views.md).
    let back = asset.current(Step::Back).map(|rel| lib.abs(asset, rel)).filter(|p| p.is_file() && !opts.single_view);
    let src = back.as_ref().map(|b| front_in_use(b, &picture)).unwrap_or_else(|| picture.clone());
    let front_drawn = src != picture;
    let sides_missing = back.as_ref().is_some_and(|b| Side::BOTH.iter().any(|&side| !side_view(b, side).is_file()));
    if back.is_some() {
        let missing = PIXAL3D_MV.missing(&r.models_dir);
        ensure!(
            missing.is_empty(),
            "This asset has a back picture, and building from more views needs {} ({}), which is not downloaded yet. \
             Open Setup to download it.",
            PIXAL3D_MV.label,
            artlab_engines::catalog::human_bytes(PIXAL3D_MV.total_bytes())
        );
    }
    // Sides missing beside an older back are drawn here, with the edit model.
    let res = artlab_core::settings::ModelRes::check(opts.res.unwrap_or(s.model.res)).map_err(|e| anyhow!(e))?;
    // A chosen clean-up must be there; the default falls back to Pixal3D's own without wtivo-cli.
    let cleanup = match opts.cleanup {
        Some(c) => {
            if c == Cleanup::Watertight {
                watertight_ready(r)?;
            }
            c
        }
        None => cleanup_or_fallback(r, s.model.cleanup),
    };
    let ed = if sides_missing { Some(Editor::new(r, s)?) } else { None };
    let dir_rel = lib.next_version_path(asset, Step::Model, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let seed = opts.seed.unwrap_or(asset.seed);
    let log = dir.join("log.txt");
    let glb = dir.join("model.glb");
    let atlas = opts.atlas.map_or(2048, |a| a.clamp(512, 8192).next_power_of_two().min(8192));
    let mut settings = serde_json::json!({ "seed": seed, "gss": s.model.gss, "no_fa": s.model.no_fa, "res": res,
        "fov": pixal3d::DEFAULT_FOV, "faces": pixal3d::FULL_FACES, "atlas": atlas, "views": 1, "front_drawn": front_drawn });
    // Flow steps for this run (a pixal3d.cpp patch reads them; an engine without it keeps 12, docs/model-and-refine.md#pixal3d).
    let steps_env = |inv: Invocation| -> Invocation {
        let mut inv = inv;
        if let Some(n) = opts.shape_steps {
            inv = inv.env("PIXAL3D_SHAPE_STEPS", n.clamp(1, 100).to_string());
        }
        if let Some(n) = opts.texture_steps {
            inv = inv.env("PIXAL3D_TEXTURE_STEPS", n.clamp(1, 100).to_string());
        }
        inv
    };

    // The four pictures, placed for the turntable: the front framed like pixal3d.cpp's single view,
    // the others at its height. A back whose outline is not the front's mirrored (another pose, or
    // the subject's own back where the picture was not taken from the front) would break the
    // build, so then the model is made from the front alone.
    let mut front_only = None;
    let mut drew_sides = false;
    let mut rig = Vec::new();
    let mut report = Vec::new();
    if let Some(back) = &back {
        let front_cut = artlab_geo::picture::open(&src).with_context(|| format!("reading {}", src.display()))?.to_rgba8();
        let staged = artlab_geo::views::stage_front(&front_cut)?;
        let back_cut = artlab_geo::picture::open(back).with_context(|| format!("reading {}", back.display()))?.to_rgba8();
        let back_placed = artlab_geo::views::place_back(&back_cut, &staged)?;
        let agree = artlab_geo::views::mirror_agreement(&back_placed, &staged);
        let same = artlab_geo::views::sameness(&back_placed, &staged);
        settings["back_sameness"] = serde_json::json!(same);
        let need = opts.views.as_ref().map_or(artlab_geo::views::MIN_OUTLINE_AGREEMENT, |v| v.back_match.clamp(0.0, 1.0));
        settings["back_match"] = serde_json::json!(need);
        if agree < need {
            front_only = Some(serde_json::json!({ "front_only_back_agreement": agree }));
        } else if same >= artlab_geo::views::SECOND_FRONT {
            front_only = Some(serde_json::json!({ "front_only_second_front": same }));
        } else {
            if sides_missing {
                // A back drawn before sides were: draw them now, beside it, and keep them there.
                let mut rep = SidesReport::beside(back).unwrap_or_default();
                let todo: Vec<Side> = Side::BOTH.into_iter().filter(|&side| !side_view(back, side).is_file()).collect();
                for (k, side) in todo.iter().enumerate() {
                    let (lo, hi) = (0.2 * k as f32 / todo.len() as f32, 0.2 * (k + 1) as f32 / todo.len() as f32);
                    let log = log_path(lib, asset, &PathBuf::from(back.file_name().unwrap_or_default()));
                    rep.set(
                        draw_side(
                            ed.as_ref().context("no edit model")?,
                            r,
                            lib,
                            asset,
                            &src,
                            back,
                            *side,
                            artlab_core::recipes::BACK_SEED,
                            &opts.views.clone().unwrap_or_default(),
                            &log,
                            &mut scaled(on, lo, hi),
                            cancel,
                        )
                        .await?,
                    );
                }
                rep.write(back)?;
                drew_sides = true;
            }
            let sides = SidesReport::beside(back).unwrap_or_default();
            let gauge = artlab_geo::pixel_match::gauge_camera();
            rig.push(artlab_geo::views::RigView { azimuth: 0, image: staged.clone(), cam_to_world: gauge });
            let mut placed_sides = Vec::new();
            for side in Side::BOTH {
                let p = side_view(back, side);
                let cut = artlab_geo::picture::open(&p).with_context(|| format!("reading {}", p.display()))?.to_rgba8();
                let placed = artlab_geo::views::place_side(&cut, &staged, &back_placed)?;
                let rep = sides.get(side);
                report.push(serde_json::json!({"azimuth": side.azimuth(), "source": "drawn side",
                    "facing": rep.map(|r| r.facing), "mirrored": rep.is_some_and(|r| r.mirrored)}));
                placed_sides.push((side, placed));
            }
            report.insert(1, serde_json::json!({"azimuth": 180, "source": "back picture", "outline_agreement": agree}));
            settings["sides_agreement"] = serde_json::json!(artlab_geo::views::mirror_agreement(&placed_sides[1].1, &placed_sides[0].1));
            let [(_, left), (_, right)]: [(Side, image::RgbaImage); 2] =
                placed_sides.try_into().map_err(|_| anyhow!("two sides expected"))?;
            for (az, image) in [(90, left), (180, back_placed), (270, right)] {
                rig.push(artlab_geo::views::RigView { azimuth: az, image, cam_to_world: artlab_geo::views::turntable(gauge, az) });
            }
        }
    }

    if rig.is_empty() {
        let mut part = scaled(on, if drew_sides { 0.2 } else { 0.0 }, 1.0);
        let req = model_request(s, &src, seed, res, &dir);
        let built = pixal3d_build(
            r,
            &steps_env(pixal3d::model_command(r, &req)),
            &req,
            pixal3d::FULL_FACES,
            atlas,
            cleanup,
            &log,
            &mut part,
            cancel,
        )
        .await?;
        record_resolution(&mut settings, built.used);
        record_cleanup(&mut settings, cleanup, &built);
        record_flow_steps(&mut settings, &log);
        if let Some(mut why) = front_only {
            settings["front_only"] = why.clone();
            why["views"] = serde_json::json!([]);
            why["front_drawn"] = serde_json::json!(front_drawn);
            std::fs::write(dir.join("views.json"), serde_json::to_string_pretty(&why)?)?;
        }
        let mut rec = Record::new(
            "model",
            &format!("pixal3d.cpp trellis-cli (Pixal3D single view) + {}post-replay", cleanup_engine(cleanup)),
            FileRef::of(&glb)?,
            &cleanup_licences(&["pixal3d-sv", "dinov3", "pixal3d.cpp"], cleanup),
            settings,
        );
        rec.engine_version = Some(PIXAL3D_VK.commit.into());
        rec.inputs.push(FileRef::of(&src)?);
        rec.inherit_licences(&src);
        if front_drawn {
            rec.inputs.push(FileRef::of(&picture)?);
            rec.inherit_licences(&picture);
            // A drawn front has no record of its own: it was drawn in the Back step.
            if let Some(b) = &back {
                rec.inherit_licences(b);
            }
        }
        rec.models = model_files(false);
        rec.write()?;
        return Ok(dir_rel.join("model.glb"));
    }

    let back = back.context("a four-view build needs a back picture")?;
    let fov = pixal3d::DEFAULT_FOV;
    let views = dir.join("views");
    artlab_geo::views::write_rig(&views, &rig, fov, 1.0)?;
    let views_json = serde_json::json!({ "views": report, "front_drawn": front_drawn });
    std::fs::write(dir.join("views.json"), serde_json::to_string_pretty(&views_json)?)?;

    let req = model_request(s, &src, seed, res, &dir);
    let mut part = scaled(on, if drew_sides { 0.2 } else { 0.0 }, 1.0);
    let built = pixal3d_build(
        r,
        &steps_env(pixal3d::model_command_views(r, &views, &req)),
        &req,
        pixal3d::FULL_FACES,
        atlas,
        cleanup,
        &log,
        &mut part,
        cancel,
    )
    .await?;
    record_resolution(&mut settings, built.used);
    record_cleanup(&mut settings, cleanup, &built);
    record_flow_steps(&mut settings, &log);
    // trellis-cli stages its own copy of the rig beside the model; Pixel Match reads this one.
    let paint = glb.with_extension("svviews");
    std::fs::remove_dir_all(&paint).ok();
    artlab_geo::views::write_rig(&paint, &rig, fov, 1.0)?;
    settings["views"] = serde_json::json!(4);
    settings["view_sources"] = views_json["views"].clone();
    let mut rec = Record::new(
        "model",
        &format!(
            "pixal3d.cpp trellis-cli (Pixal3D, four views) + {}post-replay; back and sides by stable-diffusion.cpp sd-cli (edit)",
            cleanup_engine(cleanup)
        ),
        FileRef::of(&glb)?,
        &cleanup_licences(&["pixal3d-sv", "dinov3", "pixal3d.cpp", "stable-diffusion.cpp"], cleanup),
        settings,
    );
    rec.engine_version = Some(PIXAL3D_VK.commit.into());
    // Whatever drew the back, sides and front (FLUX.2 klein or Qwen-Image 2.1) is in the back's
    // record; sides drawn here are added.
    rec.inherit_licences(&back);
    if let Some(ed) = ed.as_ref().filter(|_| drew_sides) {
        rec.add_licence(ed.component());
    }
    rec.inputs.push(FileRef::of(&src)?);
    if front_drawn {
        rec.inputs.push(FileRef::of(&picture)?);
    }
    rec.inputs.push(FileRef::of(&back)?);
    for side in Side::BOTH {
        rec.inputs.push(FileRef::of(&side_view(&back, side))?);
    }
    rec.models = model_files(true);
    rec.write()?;
    Ok(dir_rel.join("model.glb"))
}

/// The 3D detail a model was built at, from its record.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDetail {
    /// What was asked (`--res`); 1024 for every model from before the setting.
    pub asked: u32,
    /// What the engine used, when it stepped down for its token budget (newer models only).
    pub used: Option<u32>,
    pub tokens: Option<u32>,
    pub seconds: Option<f64>,
    /// Made by Fix a spot from this model (relative to the asset folder), with this many spots.
    pub fixed_from: Option<(String, usize)>,
    /// Made by Hero face (a head grafted on).
    pub hero: bool,
    /// Made by Refine detail (Hi3D or Direct3D-V3) at this grid (512 / 1024 / 1536).
    pub refined: Option<u32>,
    /// Made by Texture (UltraTex) at this many pixels per view.
    pub textured: Option<u32>,
    /// Flow steps (shape, texture) and texture size, when the build recorded them (docs/model-and-refine.md#pixal3d).
    pub flow_steps: Option<(u32, u32)>,
    pub atlas: Option<u32>,
    /// The clean-up after the decode (docs/watertight.md).
    pub cleanup: Cleanup,
    /// Made by Straighten: turned this many degrees about x and about the depth axis.
    pub straightened: Option<(f32, f32)>,
    /// What built the geometry (kept through refines, paints and fixes of it).
    pub engine: ModelEngine,
    /// Which engine refined it, when `refined` (records from before Direct3D-V3: Hi3D).
    pub refine_engine: artlab_core::settings::RefineEngine,
    /// A VecShape build without Direct3D-V3's fine detail (docs/model-and-refine.md#the-switches).
    pub vecshape_alone: bool,
    /// A VecShape build left grey, not painted since (docs/model-and-refine.md#the-switches).
    pub unpainted: bool,
}

impl ModelDetail {
    pub fn of(glb: &Path) -> Option<Self> {
        let rec = Record::read(glb)?;
        let num = |k: &str| rec.settings.get(k).and_then(|v| v.as_u64()).map(|v| v as u32);
        let fixed_from = rec
            .settings
            .get("fixed_from")
            .and_then(|v| v.as_str())
            .map(|f| (f.to_string(), rec.settings.get("spots").and_then(|s| s.as_array()).map_or(0, |s| s.len())));
        Some(Self {
            asked: num("res").unwrap_or(1024),
            used: num("res_used"),
            tokens: num("tokens"),
            seconds: rec.seconds,
            fixed_from,
            hero: rec.settings.get("hero_from").is_some(),
            refined: rec
                .settings
                .get("refined_from")
                .and(rec.settings.get("refine"))
                .and_then(|r| r.get("res"))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            textured: rec
                .settings
                .get("textured_from")
                .and(rec.settings.get("texture"))
                .and_then(|t| t.get("view_px"))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            flow_steps: num("shape_steps").zip(num("texture_steps")),
            atlas: num("atlas"),
            cleanup: if rec.settings.get("cleanup").and_then(|v| v.as_str()) == Some("watertight") {
                Cleanup::Watertight
            } else {
                Cleanup::Pixal3d
            },
            straightened: rec.settings.get("straightened_from").and(rec.settings.get("straighten")).map(|t| {
                let deg = |k: &str| t.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                (deg("x"), deg("z"))
            }),
            refine_engine: match rec.settings.get("refine").and_then(|r| r.get("engine")).and_then(|v| v.as_str()) {
                Some("d3v3") => artlab_core::settings::RefineEngine::D3v3,
                _ => artlab_core::settings::RefineEngine::Hi3d,
            },
            engine: if rec.settings.get("engine").and_then(|v| v.as_str()) == Some(ModelEngine::D3v3.id()) {
                ModelEngine::D3v3
            } else {
                ModelEngine::Pixal3d
            },
            vecshape_alone: rec.settings.get("engine").and_then(|v| v.as_str()) == Some(ModelEngine::D3v3.id())
                && rec.settings.get("d3v3").is_some_and(|d| d.is_null()),
            unpainted: rec.settings.get("painted").and_then(|v| v.as_bool()) == Some(false),
        })
    }

    /// The detail of the geometry on screen: a refine's grid, else the grid the engine used.
    pub fn grid(&self) -> u32 {
        self.refined.unwrap_or(self.used.unwrap_or(self.asked))
    }
}

/// Where each picture of a four-view build came from (`views.json` beside the model).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct ViewSource {
    pub azimuth: u32,
    /// "back picture" or "drawn side" ("redrawn render" in older models).
    pub source: String,
    /// The back picture's outline against the front's mirrored.
    #[serde(default)]
    pub outline_agreement: Option<f64>,
    /// A side's facing score (positive: faces the right way), see [`SideReport::facing`].
    #[serde(default)]
    pub facing: Option<f64>,
    #[serde(default)]
    pub mirrored: bool,
    /// Old builds: how well the back picture matched the model when it was not used.
    #[serde(default)]
    pub back_picture_agreement: Option<f64>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ViewsReport {
    pub views: Vec<ViewSource>,
    /// Built from the front alone because the back picture's outline didn't match (this agreement).
    #[serde(default)]
    pub front_only_back_agreement: Option<f64>,
    /// Built from the front alone because the back looked like the front itself (this likeness).
    #[serde(default)]
    pub front_only_second_front: Option<f64>,
    /// The front was a straight front drawn from the picture (docs/four-views.md).
    #[serde(default)]
    pub front_drawn: bool,
}

impl ViewsReport {
    pub fn beside(glb: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(glb.with_file_name("views.json")).ok()?).ok()
    }

    /// How many pictures the model was built from: the front (never listed in `views`) and the views added to it.
    pub fn count(&self) -> usize {
        1 + self.views.iter().filter(|v| v.azimuth % 360 != 0).count()
    }
}

fn model_request(s: &Settings, cutout: &Path, seed: u64, res: u32, dir: &Path) -> pixal3d::ModelRequest {
    pixal3d::ModelRequest {
        cutout: cutout.to_path_buf(),
        seed,
        gss: s.model.gss,
        no_fa: s.model.no_fa,
        res,
        dump: dir.join("model.post.bin"),
        glb: dir.join("model.glb"),
    }
}

/// The grid the engine really used, and its token count; "res" stays what was asked, so a rebuild
/// asks the same (a grid over the token budget steps down by 128, docs/model-and-refine.md#3d-detail).
fn record_resolution(settings: &mut serde_json::Value, used: Option<(u32, u32)>) {
    if let Some((res, tokens)) = used {
        settings["res_used"] = serde_json::json!(res);
        settings["tokens"] = serde_json::json!(tokens);
    }
}

/// The flow steps the engine used, from its `[artlab] flow steps: shape N, texture M` line (pixal3d-flow-steps.patch);
/// an engine without the patch prints nothing and used 12 for both.
fn record_flow_steps(settings: &mut serde_json::Value, log: &Path) {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let (shape, texture) = flow_steps_in(&text).unwrap_or((12, 12));
    settings["shape_steps"] = serde_json::json!(shape);
    settings["texture_steps"] = serde_json::json!(texture);
}

fn flow_steps_in(log: &str) -> Option<(u32, u32)> {
    let line = log.lines().rev().find_map(|l| l.split_once("[artlab] flow steps: ").map(|(_, r)| r))?;
    let (shape, texture) = line.split_once(", texture ")?;
    Some((shape.trim_start_matches("shape ").trim().parse().ok()?, texture.trim().parse().ok()?))
}

/// The flow weights a model was built with: the single-view family, or the multi-view one.
fn model_files(multi_view: bool) -> Vec<ModelFile> {
    [&PIXAL3D_SV, &PIXAL3D_MV]
        .iter()
        .flat_map(|set| set.files.iter())
        .filter(|f| f.name.ends_with(".gguf"))
        .filter(|f| if multi_view { !f.name.contains("_sv") } else { !f.name.contains("_mv") })
        .map(|f| ModelFile { role: f.name.into(), file: f.name.into(), sha256: Some(f.sha256.into()) })
        .collect()
}

/// What [`pixal3d_build`] learnt from its engines.
#[derive(Debug, Default)]
struct Built {
    /// The grid and token count trellis-cli used.
    used: Option<(u32, u32)>,
    /// The watertight clean-up's result, when it ran.
    watertight: Option<wtivo::Done>,
}

/// The watertight clean-up's engine, before a build that needs it starts its hour of work.
fn watertight_ready(r: &Resolved) -> Result<()> {
    ready(&r.wtivo, WTIVO_ENGINE.label)?;
    ensure!(
        pixal3d::has_raw_dump(r),
        "The watertight clean-up needs artlab's pixal3d.cpp, not one of your own (Setup › Engines), or choose the Pixal3D clean-up."
    );
    Ok(())
}

/// The clean-up a run gets: watertight only when wtivo-cli and a raw-dump pixal3d.cpp are there, else Pixal3D's own.
pub fn cleanup_or_fallback(r: &Resolved, wanted: Cleanup) -> Cleanup {
    if wanted == Cleanup::Watertight && watertight_ready(r).is_err() { Cleanup::Pixal3d } else { wanted }
}

/// The record's note on the clean-up a model got (docs/watertight.md).
fn record_cleanup(settings: &mut serde_json::Value, cleanup: Cleanup, built: &Built) {
    settings["cleanup"] = serde_json::json!(cleanup.id());
    if let Some(d) = &built.watertight {
        settings["watertight"] = serde_json::json!({ "engine": WTIVO_ENGINE.dir, "points": wtivo::POINTS,
            "lambda_fill": wtivo::LAMBDA_FILL, "closed": d.watertight, "bad_edges": d.bad_edges, "faces": d.faces });
    }
}

/// The clean-up's engine in a record's engine line ("wtivo-cli (watertight) + ").
fn cleanup_engine(cleanup: Cleanup) -> &'static str {
    match cleanup {
        Cleanup::Pixal3d => "",
        Cleanup::Watertight => "wtivo-cli (watertight clean-up) + ",
    }
}

/// A model build's licence keys with the clean-up's engine.
fn cleanup_licences<'a>(keys: &[&'a str], cleanup: Cleanup) -> Vec<&'a str> {
    let mut out = keys.to_vec();
    if cleanup == Cleanup::Watertight {
        out.push("wtivo-cli");
    }
    out
}

/// The clean-up a model got, from its record (models from before the watertight clean-up: Pixal3D's).
pub fn cleanup_of(glb: &Path) -> Cleanup {
    // Models without a record, or from before the watertight clean-up, got Pixal3D's own.
    ModelDetail::of(glb).map_or(Cleanup::Pixal3d, |d| d.cleanup)
}

/// trellis-cli up to the raw decode, then the clean-up, then artlab's upright frame. Pixal3D's clean-up is post-replay's
/// on trellis-cli's dump. The watertight one (docs/watertight.md) closes trellis-cli's raw decode with wtivo-cli into a new dump
/// with the same voxel PBR, which takes `model.post.bin`'s place, and post-replay only decimates and paints it.
#[allow(clippy::too_many_arguments)]
async fn pixal3d_build(
    r: &Resolved,
    inv: &Invocation,
    req: &pixal3d::ModelRequest,
    faces: u32,
    atlas: u32,
    cleanup: Cleanup,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Built> {
    let mut built = Built::default();
    let watertight = cleanup == Cleanup::Watertight;
    let raw_decode = req.dump.with_file_name("model.raw.bin");
    let inv = if watertight { inv.clone().env(pixal3d::DUMP_RAW, raw_decode.to_string_lossy()) } else { inv.clone() };
    let (engine_end, cleanup_start) = if watertight { (0.5, 0.6) } else { (0.55, 0.55) };
    let mut used = None;
    {
        let mut on1 = scaled(on, 0.0, engine_end);
        let mut tracker = ModelProgress::default();
        engine(&inv, log, cancel, "The 3D engine", |line| {
            if pixal3d::is_no_gpu(line) {
                return Control::Abort("pixal3d.cpp found no usable GPU (Vulkan). Check `vulkaninfo --summary`.".into());
            }
            if let Some(u) = pixal3d::resolution_used(line) {
                used = Some(u);
            }
            if let Some(p) = tracker.feed(line) {
                on1(p);
            }
            Control::Continue
        })
        .await?;
    }
    built.used = used;
    ensure!(req.dump.is_file(), "The 3D engine finished without writing its model data");
    let raw = req.glb.with_file_name("model.raw.glb");
    let mut replay_inv = pixal3d::replay_command(r, &req.dump, &raw, faces, atlas);
    if watertight {
        ensure!(
            raw_decode.is_file(),
            "The 3D engine finished without writing its raw decode (is pixal3d.cpp built with the raw-dump patch?)"
        );
        let closed = req.dump.with_file_name("model.wtivo.bin");
        let mut on_w = scaled(on, engine_end, cleanup_start);
        let mut done = None;
        let ran = engine(&wtivo::command(r, &raw_decode, &req.dump, &closed), log, cancel, "The watertight clean-up", |line| {
            if let Some(mut p) = wtivo::progress(line) {
                p.phase = format!("Closing the surface: {}", p.phase.to_lowercase());
                on_w(p);
            }
            if let Some(d) = wtivo::parse_done(line) {
                done = Some(d);
            }
            Control::Continue
        })
        .await;
        // 0.1–0.2 GB each; the log keeps what went wrong.
        std::fs::remove_file(&raw_decode).ok();
        if ran.is_err() {
            std::fs::remove_file(&closed).ok();
        }
        ran?;
        ensure!(closed.is_file(), "The watertight clean-up finished without writing its model data");
        // The closed mesh with the same voxel PBR is the model's data from now on (Quick finish replays it).
        std::fs::rename(&closed, &req.dump)?;
        built.watertight = done;
        replay_inv = replay_inv.args(pixal3d::NO_REMESH);
    }
    {
        let mut on2 = scaled(on, cleanup_start, 0.98);
        engine(&replay_inv, log, cancel, "The clean-up", |line| {
            if let Some(mut p) = pixal3d::parse_replay(line) {
                p.phase = format!("Cleaning up: {}", p.phase.to_lowercase());
                on2(p);
            }
            Control::Continue
        })
        .await?;
    }
    upright(&raw, &req.glb)?;
    on(Progress::new("Done", Some(1.0)));
    Ok(built)
}

async fn finished(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    ready(&r.post_replay, PIXAL3D_VK.label)?;
    let model_glb = input(lib, asset, Step::Model)?;
    let dump = model_glb.with_file_name("model.post.bin");
    if !dump.is_file() && hero::hero_from(&model_glb).is_some() {
        bail!(
            "This 3D model has a hero face grafted on. Quick finish works from the engine's own data and would lose it: use Make game-ready instead."
        );
    }
    if !dump.is_file() && refine::refined_from(&model_glb).is_some() {
        bail!(
            "This 3D model was refined (Refine detail). Quick finish works from the engine's own data and would lose the refinement: use Make game-ready instead."
        );
    }
    if !dump.is_file() && texture::textured_from(&model_glb).is_some() {
        bail!(
            "This 3D model was painted again with UltraTex. Quick finish works from the engine's own data and would lose that paint: use Make game-ready instead."
        );
    }
    if !dump.is_file() && straighten::straightened_from(&model_glb).is_some() {
        bail!(
            "This 3D model was straightened. Quick finish works from the engine's own data and would lose the turn: use Make game-ready instead."
        );
    }
    if !dump.is_file() && fix::fixed_from(&model_glb).is_some() {
        bail!(
            "This 3D model was fixed by hand (Fix a spot). Quick finish works from the engine's own data and would lose the fix: use Make game-ready instead."
        );
    }
    if !dump.is_file() && d3v3_model::built_by_d3v3(&model_glb) {
        bail!(
            "This 3D model was made by VecShape. Quick finish works from Pixal3D's own data, which it doesn't have: use Make game-ready instead."
        );
    }
    ensure!(dump.is_file(), "The 3D model's data ({}) is missing; make the 3D model again.", dump.display());
    let faces = opts.finish_faces.unwrap_or(s.finish.faces).clamp(1_000, 1_000_000);
    let atlas = opts.finish_atlas.unwrap_or(s.finish.atlas).clamp(256, 8192);
    let dir_rel = lib.next_version_path(asset, Step::Finished, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let raw = dir.join("finished.raw.glb");
    let out = dir.join("finished.glb");
    // A watertight model's dump is closed already: post-replay only decimates and paints it (docs/watertight.md).
    let cleanup = cleanup_of(&model_glb);
    let mut inv = pixal3d::replay_command(r, &dump, &raw, faces, atlas);
    if cleanup == Cleanup::Watertight {
        inv = inv.args(pixal3d::NO_REMESH);
    }
    engine(&inv, &dir.join("log.txt"), cancel, "Finish", |line| {
        if let Some(p) = pixal3d::parse_replay(line) {
            on(p);
        }
        Control::Continue
    })
    .await?;
    upright(&raw, &out)?;
    let mut rec = Record::new(
        "finished",
        "pixal3d.cpp post-replay",
        FileRef::of(&out)?,
        &["pixal3d-sv", "dinov3", "pixal3d.cpp"],
        serde_json::json!({ "faces": faces, "atlas": atlas, "cleanup": cleanup.id() }),
    );
    rec.engine_version = Some(PIXAL3D_VK.commit.into());
    rec.inputs.push(FileRef::of(&model_glb)?);
    rec.inherit_licences(&model_glb);
    rec.write()?;
    Ok(dir_rel.join("finished.glb"))
}

/// post-replay's GLB → glTF's upright, front-facing frame, with core-glTF textures (JPEG/PNG
/// instead of the WebP extension many readers refuse). Removes the raw file.
fn upright(raw: &Path, out: &Path) -> Result<()> {
    ensure!(raw.is_file(), "the clean-up finished without writing {}", raw.display());
    let mut glb = artlab_geo::glb::Glb::read(raw)?;
    artlab_geo::frame::stand_up(&mut glb)?;
    artlab_geo::textures::webp_to_core(&mut glb, 92)?;
    glb.write(out)?;
    std::fs::remove_file(raw).ok();
    Ok(())
}

// ------------------------------------------------------------------------------------ game-ready

/// Accept a remesh within ±20 % of the quad target; otherwise try once more.
const QUAD_TOLERANCE: f32 = 0.2;

/// One level of detail in `report.json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LodReport {
    pub file: String,
    pub budget: u32,
    pub triangles: usize,
    pub quads: usize,
    pub faces: usize,
    /// Share of faces that are quads.
    pub quad_share: f32,
    /// Share of vertices whose valence isn't 4.
    pub irregular_share: f32,
    pub uv_charts: u32,
    pub texture: u32,
    /// Share of texels the bake had to fill from the closest point (its ray found nothing).
    pub bake_misses: f32,
    pub bytes: u64,
    /// Quad targets sent to the remesher and what came back (LATO.2: vertices asked and made).
    pub remesh_attempts: Vec<(u32, u32)>,
    /// What Pixel Match did on this LOD (None: off, or the model has no saved cameras).
    #[serde(default)]
    pub pixel_match: Option<PixelMatchReport>,
    /// LATO.2 made far fewer vertices than asked: the model's scaffold allows no more (docs/game-ready.md#triangles-with-lato2).
    #[serde(default)]
    pub lato_ceiling: bool,
    /// LATO.2's scaffold: the closed-up model's active 64³ voxels.
    #[serde(default)]
    pub lato_voxels: Option<usize>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PixelMatchReport {
    pub views: Vec<artlab_geo::pixel_match::ViewReport>,
    /// The model's own paint was colour-matched spot by spot (else with one shift).
    pub local_colour: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GameReadyReport {
    pub options: GameReadyOptions,
    pub source_triangles: usize,
    pub height_m: f32,
    pub lods: Vec<LodReport>,
    pub seconds: f64,
}

impl GameReadyReport {
    pub const FILE: &'static str = "report.json";

    /// The report beside a game-ready GLB, if it is there and readable.
    pub fn beside(glb: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(glb.parent()?.join(Self::FILE)).ok()?;
        serde_json::from_str(&text).ok()
    }
}

fn check(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Cancelled.into());
    }
    Ok(())
}

/// CPU-heavy work on this worker thread, without starving the runtime's other tasks.
fn cpu<T>(f: impl FnOnce() -> T) -> T {
    tokio::task::block_in_place(f)
}

/// Run AutoRemesher once; returns its quads (as read back) and how many there are.
async fn remesh_once(
    r: &Resolved,
    input: &Path,
    out: &Path,
    target: u32,
    adaptivity: f32,
    log: &Path,
    cancel: &CancellationToken,
) -> Result<(PolyMesh, u32)> {
    std::fs::remove_file(out).ok();
    let req = autoremesher::RemeshRequest { input: input.into(), output: out.into(), target_quads: target, adaptivity };
    engine(&autoremesher::command(r, &req), log, cancel, "The quad remesher", |_| Control::Continue).await?;
    ensure!(out.is_file(), "The quad remesher finished without writing {}", out.display());
    let mesh = PolyMesh::read_obj(out)?;
    let quads = mesh.faces.iter().filter(|f| f.len() == 4).count() as u32;
    ensure!(quads > 0, "The quad remesher made no quads; see {}", log.display());
    Ok((mesh, quads))
}

/// AutoRemesher at `wanted` quads, calibrated: `ratio` (quads made per quad asked, from earlier
/// runs on this model) sets the first target; up to `retries` more runs while the result is off by more than
/// [`QUAD_TOLERANCE`]; the closest is kept.
#[allow(clippy::too_many_arguments)]
async fn remesh_calibrated(
    r: &Resolved,
    input: &Path,
    work: &Path,
    tag: usize,
    wanted: u32,
    go: &GameReadyOptions,
    ratio: &mut Option<f32>,
    log: &Path,
    cancel: &CancellationToken,
) -> Result<(PolyMesh, Vec<(u32, u32)>)> {
    let mut asked = ratio.map(|q| (wanted as f32 / q).round() as u32).unwrap_or(wanted).clamp(100, 400_000);
    let out = work.join(format!("quads-{tag}-0.obj"));
    let (mut best, mut got) = remesh_once(r, input, &out, asked, go.adaptivity, log, cancel).await?;
    let mut best_got = got;
    let mut attempts = vec![(asked, got)];
    *ratio = Some(got as f32 / asked as f32);
    for k in 1..=go.retries {
        let Some(next) = autoremesher::retarget(wanted, asked, got, QUAD_TOLERANCE) else { break };
        check(cancel)?;
        let out = work.join(format!("quads-{tag}-{k}.obj"));
        let (mesh, n) = remesh_once(r, input, &out, next, go.adaptivity, log, cancel).await?;
        attempts.push((next, n));
        *ratio = Some(n as f32 / next as f32);
        (asked, got) = (next, n);
        if n.abs_diff(wanted) < best_got.abs_diff(wanted) {
            (best, best_got) = (mesh, n);
        }
    }
    Ok((best, attempts))
}

/// The chosen remesher's engine (and LATO.2's weights) are installed.
fn remesher_ready(r: &Resolved, remesher: Remesher) -> Result<()> {
    match remesher {
        Remesher::AutoRemesher => ready(&r.autoremesher, AUTOREMESHER.label),
        Remesher::Lato2 => lato::ready_check(r),
    }
}

fn chain_name(remesher: Remesher) -> &'static str {
    match remesher {
        Remesher::AutoRemesher => "artlab game-ready (voxel remesh, AutoRemesher, xatlas, cage bake)",
        Remesher::Lato2 => "artlab game-ready (voxel remesh, LATO.2, xatlas, cage bake)",
    }
}

fn chain_licences(remesher: Remesher) -> Vec<&'static str> {
    let mesher = match remesher {
        Remesher::AutoRemesher => "autoremesher",
        Remesher::Lato2 => "lato2",
    };
    vec!["pixal3d-sv", "dinov3", "pixal3d.cpp", mesher, "xatlas"]
}

fn chain_commit(remesher: Remesher) -> &'static str {
    match remesher {
        Remesher::AutoRemesher => AUTOREMESHER.commit,
        Remesher::Lato2 => LATO2_ENGINE.dir,
    }
}

/// What a LATO.2 run showed about the model's ceiling, kept beside the model for Game-ready (docs/game-ready.md#triangles-with-lato2).
fn record_reach(model_glb: &Path, report: &GameReadyReport) {
    for l in &report.lods {
        if let (Some(voxels), Some(made)) = (l.lato_voxels, l.remesh_attempts.iter().map(|a| a.1).max()) {
            lato::record(model_glb, voxels, made, l.lato_ceiling);
        }
    }
}

async fn game_ready(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    if asset.want == Want::Props {
        return sheet::game_ready(r, lib, asset, s, opts, on, cancel).await;
    }
    let started = std::time::Instant::now();
    let model_glb = input(lib, asset, Step::Model)?;
    let go = opts.game.clone().unwrap_or_else(|| s.game_ready.options(Kind::of(asset.want))).sane();
    remesher_ready(r, go.remesher)?;
    let dir_rel = lib.next_version_path(asset, Step::GameReady, "");
    let dir = lib.abs(asset, &dir_rel);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let log = dir.join("log.txt");
    let name = artlab_core::library::slug(&asset.name, 32);

    on(Progress::new("Reading the 3D model", Some(0.0)));
    let src = cpu(|| Source::load(&model_glb))?;
    check(cancel)?;
    let place = Placement::standing(src.bounds, go.height_m);
    let views = saved_views(&model_glb, go.pixel_match);
    let (reports, _) =
        bake_chain(r, &src, views.as_ref(), &go, place, None, &dir, &name, &work, &log, &mut scaled(on, 0.05, 1.0), cancel).await?;
    let report = GameReadyReport {
        options: go.clone(),
        source_triangles: src.high.triangles.len(),
        height_m: go.height_m,
        lods: reports,
        seconds: started.elapsed().as_secs_f64(),
    };
    std::fs::write(dir.join(GameReadyReport::FILE), serde_json::to_string_pretty(&report)?)?;
    std::fs::remove_dir_all(&work).ok();
    record_reach(&model_glb, &report);
    on(Progress::new("Done", Some(1.0)));

    let out = dir.join(format!("{name}.glb"));
    let mut rec =
        Record::new("gameready", chain_name(go.remesher), FileRef::of(&out)?, &chain_licences(go.remesher), serde_json::to_value(&report)?);
    rec.engine_version = Some(chain_commit(go.remesher).into());
    rec.inputs.push(FileRef::of(&model_glb)?);
    rec.inherit_licences(&model_glb);
    rec.seconds = Some(report.seconds);
    rec.write()?;
    Ok(dir_rel.join(format!("{name}.glb")))
}

/// Pixel Match's pictures: the cameras trellis-cli saved beside the 3D model (`model.svviews/`).
fn saved_views(model_glb: &Path, wanted: bool) -> Option<(Vec<artlab_geo::pixel_match::View>, f64)> {
    let views_dir = model_glb.with_extension("svviews");
    if !(wanted && views_dir.join("transforms.json").is_file()) {
        return None;
    }
    match cpu(|| artlab_geo::pixel_match::load_views(&views_dir)) {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!("Pixel Match skipped: {e:#}");
            None
        }
    }
}

/// One full-detail model through the chain (docs/game-ready.md#the-chain): closed up, then per level of detail quads,
/// UVs, the bake and Pixel Match; written into `dir` as `<name>.glb`, `<name>-lodK.glb` and, for
/// LOD0, loose maps and the quad OBJ. Also returns LOD0 placed at `lineup`, when given.
#[allow(clippy::too_many_arguments)]
async fn bake_chain(
    r: &Resolved,
    src: &Source,
    views: Option<&(Vec<artlab_geo::pixel_match::View>, f64)>,
    go: &GameReadyOptions,
    place: Placement,
    lineup: Option<Placement>,
    dir: &Path,
    name: &str,
    work: &Path,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<(Vec<LodReport>, Option<artlab_geo::glb::Glb>)> {
    on(Progress::new("Closing it up", Some(0.0)));
    let water_obj = work.join("watertight.obj");
    let triangles = go.remesher == Remesher::Lato2;
    // LATO.2 starts from the closed-up model too: its outer surface only, so Pixal3D's inner shells don't turn into
    // holes (docs/game-ready.md#triangles-with-lato2).
    let job = cpu(|| -> Result<Option<lato::Job>> {
        let (water, _) = src.watertight(go.voxel);
        if triangles {
            return lato::prepare(&water, work).map(Some);
        }
        water.write_obj(&water_obj)?;
        Ok(None)
    })?;
    check(cancel)?;

    let levels = go.levels();
    let share = 0.9 / levels.len() as f32;
    let mut ratio = None;
    let mut reports = Vec::new();
    let mut lined_up = None;
    for (k, &(budget, texture)) in levels.iter().enumerate() {
        let lo = 0.08 + share * k as f32;
        let what = if k == 0 { String::new() } else { format!(" (LOD{k})") };
        let (mesh, attempts, ceiling) = match &job {
            Some(job) => {
                on(Progress::new(format!("Laying out triangles with LATO.2{what}"), Some(lo)));
                let made = lato::remesh(
                    r,
                    job,
                    work,
                    k,
                    lato2_vertices(budget),
                    go.retries,
                    QUAD_TOLERANCE,
                    &mut ratio,
                    log,
                    &mut scaled(on, lo, lo + share * 0.5),
                    cancel,
                )
                .await?;
                (made.mesh, made.attempts, made.ceiling)
            }
            None => {
                on(Progress::new(format!("Laying out quads{what}"), Some(lo)));
                let wanted = (budget / 2).max(100);
                let (quads, attempts) = remesh_calibrated(r, &water_obj, work, k, wanted, go, &mut ratio, log, cancel).await?;
                (quads, attempts, false)
            }
        };
        check(cancel)?;
        on(Progress::new(format!("Unwrapping and baking{what}"), Some(lo + share * 0.5)));
        let (lod, maps, painted) = cpu(|| -> Result<_> {
            let padding = if go.uv_padding > 0 { go.uv_padding } else { padding_for(texture) };
            let tidied = if triangles { tidy_triangles(mesh, src, STRAY_EDGE) } else { tidy(mesh, src) };
            let mut lod = build_lod_padded(tidied, src, texture, padding)?;
            let painted = views.map(|(v, scale)| pixel_match(&mut lod, v, *scale, &PmSettings::default()));
            let maps = encode_maps(&lod, src, go.surface_maps, METAL_ROUGH_CAP)?;
            Ok((lod, maps, painted))
        })?;
        check(cancel)?;
        let file = if k == 0 { format!("{name}.glb") } else { format!("{name}-lod{k}.glb") };
        let path = dir.join(&file);
        to_glb(&lod, place, name, &maps).write(&path)?;
        if k == 0 {
            if let Some(at) = lineup {
                lined_up = Some(to_glb(&lod, at, name, &maps));
            }
            // Loose copies for engines and modelling tools that don't read GLB.
            let base = format!("{name}-base.jpg");
            std::fs::write(dir.join(&base), &maps.base_color)?;
            if let Some(b) = &maps.normal {
                std::fs::write(dir.join(format!("{name}-normal.png")), b)?;
            }
            if let Some(b) = &maps.metal_rough {
                std::fs::write(dir.join(format!("{name}-metal-rough.jpg")), b)?;
            }
            let obj = if triangles { format!("{name}-triangles.obj") } else { format!("{name}-quads.obj") };
            write_quad_obj(&dir.join(obj), &lod, place, Some(&base))?;
            if let Some(p) = &painted {
                // White where the picture's pixels were used: the first thing to look at when a result is off.
                artlab_geo::pixel_match::trust_image(&p.trust, texture).save(dir.join(format!("{name}-trust.png")))?;
            }
        }
        let h = &lod.tidied.health;
        reports.push(LodReport {
            file,
            budget,
            triangles: lod.triangles(),
            quads: h.quads,
            faces: h.faces,
            quad_share: h.quads as f32 / h.faces.max(1) as f32,
            irregular_share: h.irregular_vertices as f32 / h.vertices.max(1) as f32,
            uv_charts: lod.uv.charts,
            texture,
            bake_misses: lod.baked.misses,
            bytes: std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
            remesh_attempts: attempts,
            pixel_match: painted.map(|p| PixelMatchReport { views: p.views, local_colour: p.local_colour }),
            lato_ceiling: ceiling,
            lato_voxels: job.as_ref().map(|j| j.prepared.active.len()),
        });
    }
    on(Progress::new("Done", Some(1.0)));
    Ok((reports, lined_up))
}

// ------------------------------------------------------------------------------------ characters

/// The rig's summary, written beside it (`rig.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RigReport {
    pub bones: usize,
    pub vertices: usize,
    /// Vertices that lost at least 1 % of their weight to the far-away clean-up (a fingertip
    /// weighted to a toe). Older reports counted every vertex touched.
    pub cleaned_vertices: usize,
    /// Vertices that only lost near-zero padding weights.
    #[serde(default)]
    pub padding_dropped: usize,
    /// Every bone and the SOMA joint it follows; None when the skeleton isn't a recognisable humanoid.
    pub mapping: Option<Vec<(String, String)>>,
    /// Why moves can't be played on it, when they can't.
    pub problem: Option<String>,
    /// How many bones got a Unity Humanoid name (the rest keep `bone_N`: hair, gear, mitten fingers).
    #[serde(default)]
    pub unity_named: usize,
    /// Bones Unity's Humanoid avatar needs that weren't found.
    #[serde(default)]
    pub unity_missing: Vec<String>,
    /// Rigged as "any shape": the auto-rigger's skeleton kept as it came, not mapped onto a human (docs/rig-and-moves.md#any-shape).
    #[serde(default)]
    pub any_shape: bool,
    /// An any-shape rig's body type for UniMate's labels, as the person chose it (docs/rig-and-moves.md#any-shape). None: not chosen,
    /// [`RigReport::body_type`] guesses it from the asset's description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<BodyType>,
    /// The person's own UniMate labels, joint name → label (the label editor, docs/rig-and-moves.md#any-shape), over the body type's.
    #[serde(default, skip_serializing_if = "OwnLabels::is_empty")]
    pub labels: OwnLabels,
    /// The model it was made from: Game-ready (older rigs) or the full 3D model.
    #[serde(default, skip_serializing_if = "crate::RigFrom::is_game_ready")]
    pub from: crate::RigFrom,
}

impl RigReport {
    pub const FILE: &'static str = "rig.json";

    pub fn beside(glb: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(glb.parent()?.join(Self::FILE)).ok()?).ok()
    }

    /// The body type UniMate labels this rig for: the person's choice, else a guess from the asset's name and
    /// description ("…fish…" → Fish), else Auto (upstream's geometric rules).
    pub fn body_type(&self, asset: &Asset) -> BodyType {
        self.body.unwrap_or_else(|| BodyType::guess(&format!("{} {}", asset.name, asset.description)))
    }

    /// Change the rig's `rig.json` (the rig itself doesn't change; UniMate moves made on it are made again with the
    /// new labels when they next play).
    fn update(glb: &Path, change: impl FnOnce(&mut Self)) -> Result<()> {
        let file = glb.parent().context("a rig file has a folder")?.join(Self::FILE);
        let mut r: Self = serde_json::from_str(&std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?)?;
        change(&mut r);
        std::fs::write(&file, serde_json::to_string_pretty(&r)?)?;
        Ok(())
    }

    /// Keep the person's body type with the rig.
    pub fn set_body(glb: &Path, body: BodyType) -> Result<()> {
        Self::update(glb, |r| r.body = Some(body))
    }

    /// Keep the person's own labels with the rig (an empty label clears that joint's; `None` clears them all).
    pub fn set_labels(glb: &Path, labels: Option<&[(String, String)]>) -> Result<()> {
        Self::update(glb, |r| match labels {
            None => r.labels.clear(),
            Some(pairs) => {
                for (joint, label) in pairs {
                    let label = label.trim();
                    if label.is_empty() {
                        r.labels.remove(joint);
                    } else {
                        r.labels.insert(joint.clone(), label.to_string());
                    }
                }
            }
        })
    }
}

/// A rig's UniMate labels as its Moves step makes them (docs/rig-and-moves.md#any-shape): for the label editor and `artlab labels`.
#[derive(Debug, Clone)]
pub struct RigLabels {
    /// Joint names, in the rig's order.
    pub names: Vec<String>,
    /// The labels UniMate gets: the person's own over the body type's.
    pub labels: Vec<String>,
    /// The body type's (or Unity names') labels.
    pub suggested: Vec<String>,
    pub body: BodyType,
    /// The facing pair by joint index (right, left), or (head end, tail tip) when `body_axis`.
    pub face: Option<artlab_geo::unimate::labels::FacePair>,
}

impl RigLabels {
    /// Whether joint `j` carries the person's own label.
    pub fn own(&self, j: usize) -> bool {
        self.labels[j] != self.suggested[j]
    }
}

/// The labels of the rig in `glb` (an any-shape rig is labelled for its body type).
pub fn rig_labels(glb: &Path, asset: &Asset) -> Result<RigLabels> {
    let report = RigReport::beside(glb).context("the rig has no rig.json")?;
    let body = if report.any_shape { report.body_type(asset) } else { BodyType::Auto };
    let sk = artlab_geo::rig::read_rig(&artlab_geo::glb::Glb::read(glb)?)?.skeleton;
    let ann = artlab_geo::unimate::annotate(&sk.names, &sk.parents, &sk.heads, body, &report.labels);
    Ok(RigLabels { names: sk.names, labels: ann.labels, suggested: ann.suggested, body: ann.body, face: ann.face })
}

/// One move in `moves.json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MoveReport {
    pub id: String,
    pub label: String,
    pub frames: usize,
    pub seconds: f32,
    pub in_place: bool,
    pub looped: bool,
    /// The largest turn (degrees) that kept an arm out of the body; 0 when none was needed.
    #[serde(default)]
    pub arm_swing: f32,
    /// Foot sliding, depth below the floor, jitter and loop seam (docs/rig-and-moves.md#which-one-for-humans); None in older
    /// reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measures: Option<artlab_geo::retarget::Measures>,
    /// Seconds this move took in this run: playing it, and for a UniMate move made fresh, making it on the rig.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took: Option<f32>,
}

pub const MOVES_FILE: &str = "moves.json";

pub fn moves_beside(glb: &Path) -> Option<Vec<MoveReport>> {
    serde_json::from_str(&std::fs::read_to_string(glb.parent()?.join(MOVES_FILE)).ok()?).ok()
}

/// The clip every humanoid check uses for SOMA's T-pose (all clips share it).
fn reference_clip() -> Result<artlab_geo::motion::Clip> {
    artlab_geo::motion::Clip::from_npz(artlab_core::moves::clip_bytes("idle").context("the idle clip is missing")?)
}

/// Rig (docs/rig-and-moves.md#the-rig): skin-tokens.cpp fits a skeleton and skin weights to the game-ready model, or to the full 3D
/// model as it is (`from`, docs/rig-and-moves.md); its far-away weights are cleaned and the rig is grafted onto the textured
/// GLB (the engine drops UVs and textures).
#[allow(clippy::too_many_arguments)]
async fn rig(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    any_shape: bool,
    body: Option<BodyType>,
    from: crate::RigFrom,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    ready(&r.skintokens, SKINTOKENS.label)?;
    weights_ready(&SKINTOKENS_F16, &r.models_dir)?;
    let src = input(lib, asset, from.step()).context(match from {
        crate::RigFrom::GameReady => "Rigging works on the game-ready model; make it game-ready first (or rig the full model)",
        crate::RigFrom::Model => "Rigging the full model needs a 3D model; build one first",
    })?;
    let dir_rel = lib.next_version_path(asset, Step::Rig, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let raw = dir.join("skintokens.glb");
    let log = dir.join("log.txt");
    on(Progress::new("Fitting a skeleton", Some(0.05)));
    let started = std::time::Instant::now();
    engine(&artlab_engines::skintokens::rig_command(r, &src, &raw), &log, cancel, "The auto-rigger", |line| {
        if artlab_engines::skintokens::is_done(line) {
            on(Progress::new("Skeleton done", Some(0.9)));
        } else if line.contains("Vulkan") || line.contains("token") {
            // No progress bar: show time passing against the measured ~25 s (~50 s for a full model of 260k vertices).
            let expect = if from == crate::RigFrom::Model { 55.0 } else { 30.0 };
            let f = (started.elapsed().as_secs_f32() / expect).min(0.85);
            on(Progress::new("Fitting a skeleton", Some(0.05 + f)));
        }
        Control::Continue
    })
    .await?;
    ensure!(raw.is_file(), "The auto-rigger finished without writing {}", raw.display());
    let name = artlab_core::library::slug(&asset.name, 32);
    let out = dir.join(format!("{name}.glb"));
    let report = cpu(|| -> Result<RigReport> {
        let mut rigged = artlab_geo::rig::read_rig(&artlab_geo::glb::Glb::read(&raw)?)?;
        let cleaned = artlab_geo::rig::clean_weights(&mut rigged, artlab_geo::rig::MAX_HOPS, artlab_geo::rig::CLOSE_SHARE);
        let (mut mapping, mut problem, mut unity_named, mut unity_missing) = (None, None, 0, Vec::new());
        let humanoid = if any_shape {
            problem = Some("rigged as any shape: human preset moves don't apply; use UniMate moves".to_string());
            None
        } else {
            Some(artlab_geo::retarget::Character::new(rigged.skeleton.clone(), &reference_clip()?, &rigged.positions, &rigged.influences))
        };
        match humanoid.unwrap_or_else(|| Err(anyhow!("any shape"))) {
            Ok(ch) => {
                // Unity Humanoid names on the body bones (docs/rig-and-moves.md), so engines map the avatar themselves.
                let names = artlab_geo::bone_names::unity_names(&ch.skeleton, &ch.map);
                unity_missing = artlab_geo::bone_names::unity_missing(&names);
                for (b, n) in names.into_iter().enumerate() {
                    if let Some(n) = n {
                        rigged.skeleton.names[b] = n;
                        unity_named += 1;
                    }
                }
                mapping = Some(
                    (0..ch.skeleton.len())
                        .map(|b| (rigged.skeleton.names[b].clone(), artlab_geo::motion::SOMA77[ch.map[b]].to_string()))
                        .collect(),
                );
            }
            Err(e) => {
                if !any_shape {
                    problem = Some(format!("{e:#}"));
                }
            }
        }
        let textured = artlab_geo::glb::Glb::read(&src)?;
        artlab_geo::rig::graft(&textured, &rigged)
            .with_context(|| format!("The rig doesn't fit {} it was made from", from.noun()))?
            .write(&out)?;
        Ok(RigReport {
            bones: rigged.skeleton.len(),
            vertices: rigged.positions.len(),
            cleaned_vertices: cleaned.moved,
            padding_dropped: cleaned.touched - cleaned.moved,
            mapping,
            problem,
            unity_named,
            unity_missing,
            any_shape,
            body: body.filter(|_| any_shape),
            labels: OwnLabels::new(),
            from,
        })
    })?;
    std::fs::write(dir.join(RigReport::FILE), serde_json::to_string_pretty(&report)?)?;
    std::fs::remove_file(&raw).ok();
    on(Progress::new("Done", Some(1.0)));
    let mut rec = Record::new(
        "rig",
        match from {
            crate::RigFrom::GameReady => "skin-tokens.cpp skintokens-cli rig + artlab weight clean-up and graft",
            crate::RigFrom::Model => "skin-tokens.cpp skintokens-cli rig (full 3D model) + artlab weight clean-up and graft",
        },
        FileRef::of(&out)?,
        &["skintokens", "skin-tokens.cpp"],
        serde_json::to_value(&report)?,
    );
    rec.engine_version = Some(SKINTOKENS.commit.into());
    rec.inputs.push(FileRef::of(&src)?);
    rec.inherit_licences(&src);
    rec.models = SKINTOKENS_F16
        .files
        .iter()
        .map(|f| ModelFile { role: f.name.into(), file: f.name.into(), sha256: Some(f.sha256.into()) })
        .collect();
    rec.write()?;
    Ok(dir_rel.join(format!("{name}.glb")))
}

/// Moves (docs/rig-and-moves.md#playing-human-moves, docs/rig-and-moves.md#any-shape): each chosen move on the rig, grounded, looped or
/// kept in place as its rules say; one glTF animation per move. Presets and Kimodo moves are SOMA clips retargeted onto humanoid
/// rigs; UniMate moves are made on the rig's own skeleton, so they also play on "any shape" rigs.
async fn animate(r: &Resolved, lib: &Library, asset: &Asset, opts: &RunOptions, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    use artlab_core::moves::MoveSource;
    let src = input(lib, asset, Step::Rig).context("Moves need a rig; rig the character first")?;
    let any_shape = RigReport::beside(&src).is_some_and(|r| r.any_shape);
    // The body type for UniMate's labels (docs/rig-and-moves.md#any-shape): a new choice is kept with the rig; humanoid rigs use their
    // names.
    if any_shape && let Some(b) = opts.body {
        RigReport::set_body(&src, b)?;
    }
    let report_now = RigReport::beside(&src);
    let body = if any_shape { report_now.as_ref().map(|r| r.body_type(asset)).unwrap_or_default() } else { BodyType::Auto };
    let own = report_now.map(|r| r.labels).unwrap_or_default();
    let ids: Vec<String> = opts.moves.clone().unwrap_or_else(|| artlab_core::moves::DEFAULT_MOVES.iter().map(|s| s.to_string()).collect());
    ensure!(!ids.is_empty(), "Pick at least one move.");
    let found: Vec<(artlab_core::moves::Preset, MoveSource)> = ids
        .iter()
        .map(|id| artlab_core::moves::find(lib.root(), id).with_context(|| format!("unknown move {id}")))
        .collect::<Result<_>>()?;
    let clips = found.iter().filter(|(_, s)| matches!(s, MoveSource::Clip(_))).count();
    if any_shape && clips > 0 {
        let names: Vec<&str> = found.iter().filter(|(_, s)| matches!(s, MoveSource::Clip(_))).map(|(p, _)| p.label.as_str()).collect();
        bail!(
            "This rig is an \"any shape\" rig: {} {} made for human skeletons. Only moves made with UniMate play on it.",
            names.join(", "),
            if names.len() == 1 { "is" } else { "are" }
        );
    }
    let kimodo_own = found.iter().any(|(p, s)| matches!(s, MoveSource::Clip(_)) && p.id.starts_with(artlab_core::moves::OWN_PREFIX));
    let unimate = found.iter().any(|(_, s)| matches!(s, MoveSource::Sentence(_)));
    let dir_rel = lib.next_version_path(asset, Step::Animate, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let name = artlab_core::library::slug(&asset.name, 32);
    let out = dir.join(format!("{name}.glb"));
    let glb = artlab_geo::glb::Glb::read(&src)?;
    let rigged = artlab_geo::rig::read_rig(&glb)?;
    let rig_dir = src.parent().context("rig folder")?.to_path_buf();
    // The human mapping when the rig has one (clips need it; UniMate moves use its feet for grounding).
    let ch = if any_shape {
        cpu(|| artlab_geo::retarget::Character::any_shape(rigged.skeleton.clone(), &rigged.positions, &rigged.influences))?
    } else {
        match cpu(|| {
            artlab_geo::retarget::Character::new(rigged.skeleton.clone(), &reference_clip()?, &rigged.positions, &rigged.influences)
        }) {
            Ok(ch) => ch,
            Err(e) if clips == 0 => {
                tracing::info!("no human mapping ({e:#}); UniMate moves only");
                cpu(|| artlab_geo::retarget::Character::any_shape(rigged.skeleton.clone(), &rigged.positions, &rigged.influences))?
            }
            Err(e) => return Err(e.context("Moves can't be played on this skeleton")),
        }
    };
    let mut animated = glb;
    let mut report = Vec::new();
    let mut made_on_rig = Vec::new();
    let n = found.len() as f32;
    for (i, (p, source)) in found.iter().enumerate() {
        check(cancel)?;
        let base = i as f32 / n;
        on(Progress::new(format!("Move {} of {}: {}", i + 1, found.len(), p.label), Some(base)));
        let play = artlab_geo::retarget::PlayOptions {
            in_place: p.in_place(),
            loop_cycle: p.loops(),
            keep_whole: p.keep_whole(),
            ground: true,
            clear_arms: true,
        };
        // For the measures (docs/rig-and-moves.md#which-one-for-humans): the same move grounded but with its travel kept, so feet that
        // slide show.
        let travel = artlab_geo::retarget::PlayOptions { in_place: false, loop_cycle: false, keep_whole: false, ..play };
        let started = std::time::Instant::now();
        let (frames, swing, fps, kept) = match source {
            MoveSource::Clip(bytes) => {
                let clip = artlab_geo::motion::Clip::from_npz(bytes)?;
                let (f, s) = cpu(|| artlab_geo::retarget::play_measured(&ch, &clip, play));
                let (kept, _) = cpu(|| artlab_geo::retarget::play_measured(&ch, &clip, travel));
                (f, s, clip.fps, kept)
            }
            MoveSource::Sentence(m) => {
                let label = p.label.clone();
                let mut sub = |pr: Progress| {
                    let f = pr.fraction.unwrap_or(0.0);
                    on(Progress::new(format!("Move {} of {}: {} · {}", i + 1, found.len(), label, pr.phase), Some(base + f / n)))
                };
                let (poses, made) = unimate_move::poses(r, &rig_dir, &rigged.skeleton, m, body, &own, &mut sub, cancel).await?;
                made_on_rig.push(made);
                let (kept, _) = cpu(|| artlab_geo::retarget::play_poses(&ch, poses.clone(), travel));
                let (f, s) = cpu(|| artlab_geo::retarget::play_poses(&ch, poses, play));
                (f, s, unimate_move::FPS, kept)
            }
        };
        let took = started.elapsed().as_secs_f32();
        let mut measures = cpu(|| artlab_geo::retarget::measure(&ch, &kept, fps, false));
        measures.seam = cpu(|| artlab_geo::retarget::measure(&ch, &frames, fps, play.loop_cycle)).seam;
        let speed = p.speed;
        artlab_geo::rig::add_animation(&mut animated, &ch.skeleton, &p.id, &frames, fps, speed)?;
        report.push(MoveReport {
            id: p.id.clone(),
            label: p.label.clone(),
            frames: frames.len(),
            seconds: frames.len() as f32 / (fps * speed),
            in_place: play.in_place,
            looped: play.loop_cycle,
            arm_swing: swing,
            measures: Some(measures),
            took: Some(took),
        });
    }
    animated.write(&out)?;
    std::fs::write(dir.join(MOVES_FILE), serde_json::to_string_pretty(&report)?)?;
    on(Progress::new("Done", Some(1.0)));
    let preset_clips = found.iter().any(|(p, s)| matches!(s, MoveSource::Clip(_)) && !p.id.starts_with(artlab_core::moves::OWN_PREFIX));
    let tool = if unimate { "artlab retarget + unimate.cpp (UniMate on the rig's own skeleton)" } else { "artlab retarget" };
    let keys: &[&str] = if preset_clips { &["kimodo-clips"] } else { &[] };
    let mut rec = Record::new("animate", tool, FileRef::of(&out)?, keys, serde_json::json!({ "moves": report, "unimate": made_on_rig }));
    rec.inputs.push(FileRef::of(&src)?);
    rec.inherit_licences(&src);
    if kimodo_own {
        for key in ["kimodo-soma-rp", "llama-3-kimodo", "kimodo.cpp"] {
            rec.add_licence(key);
        }
    }
    if unimate {
        for key in ["unimate", "flan-t5-base", "unimate.cpp"] {
            rec.add_licence(key);
        }
        rec.engine_version = Some(UNIMATE_ENGINE.dir.into());
    }
    rec.write()?;
    Ok(dir_rel.join(format!("{name}.glb")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_report_counts_the_front() {
        let four: ViewsReport = serde_json::from_value(serde_json::json!({ "views": [
            {"azimuth": 90, "source": "drawn side"}, {"azimuth": 180, "source": "back picture"}, {"azimuth": 270, "source": "drawn side"}
        ]}))
        .unwrap();
        assert_eq!(four.count(), 4);
        let front_only: ViewsReport = serde_json::from_value(serde_json::json!({ "views": [], "front_only_back_agreement": 0.5 })).unwrap();
        assert_eq!(front_only.count(), 1);
    }

    #[test]
    fn watertight_default_falls_back_without_wtivo() {
        let s = Settings { models_dir: "/nonexistent/m".into(), engines_dir: "/nonexistent/e".into(), ..Default::default() };
        assert_eq!(s.model.cleanup, Cleanup::Watertight);
        let r = Resolved::new(&s);
        assert_eq!(cleanup_or_fallback(&r, s.model.cleanup), Cleanup::Pixal3d);
        assert_eq!(cleanup_or_fallback(&r, Cleanup::Pixal3d), Cleanup::Pixal3d);
        // Models without a record got Pixal3D's own, whatever the default is now.
        assert_eq!(cleanup_of(Path::new("/nonexistent/model.glb")), Cleanup::Pixal3d);
    }

    #[test]
    fn flow_steps_from_the_log() {
        let log = "[2/6] SS proj conditioning + flow\n[artlab] flow steps: shape 20, texture 8\n      [flow] 20 steps";
        assert_eq!(flow_steps_in(log), Some((20, 8)));
        assert_eq!(flow_steps_in("[flow] 12 steps"), None);
    }

    #[test]
    fn side_tries_sit_beside_their_version() {
        let back = Path::new("/a/back-2.png");
        assert_eq!(side_try(back, Side::Left, 3), PathBuf::from("/a/back-2-left-try3.png"));
        assert_eq!(back_drawn(&side_try(back, Side::Right, 1)), PathBuf::from("/a/back-2-right-try1-drawn.png"));
    }

    #[test]
    fn use_side_try_swaps_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let back = dir.path().join("back-1.png");
        let px = |v: u8| image::RgbaImage::from_pixel(2, 2, image::Rgba([v, v, v, 255]));
        px(0).save(&back).unwrap();
        px(10).save(side_view(&back, Side::Left)).unwrap();
        px(20).save(side_try(&back, Side::Left, 2)).unwrap();
        px(30).save(back_drawn(&side_try(&back, Side::Left, 2))).unwrap();
        let rep = SidesReport {
            sides: vec![SideReport {
                side: Side::Left,
                seed: 7,
                tries: 2,
                facing: 0.4,
                mirrored: false,
                kept: vec![SideTry { n: 1, seed: 7, facing: 0.4 }, SideTry { n: 2, seed: 8, facing: 0.1 }],
                chosen: Some(1),
                own: false,
            }],
            front: None,
        };
        rep.write(&back).unwrap();
        use_side_try(&back, Side::Left, 2).unwrap();
        assert_eq!(artlab_geo::picture::open(side_view(&back, Side::Left)).unwrap().to_rgba8().get_pixel(0, 0).0[0], 20);
        assert_eq!(artlab_geo::picture::open(back_drawn(&side_view(&back, Side::Left))).unwrap().to_rgba8().get_pixel(0, 0).0[0], 30);
        let s = SidesReport::beside(&back).unwrap().get(Side::Left).cloned().unwrap();
        assert_eq!((s.seed, s.chosen, s.facing), (8, Some(2), 0.1));
        assert!(use_side_try(&back, Side::Left, 5).is_err());
    }
}
