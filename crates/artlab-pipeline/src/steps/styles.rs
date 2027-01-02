//! Art Style Library pipeline steps (docs/image-studio.md#art-styles):
//! - Generate 1–4 representative reference images for a new reusable art style with Qwen-Image 2.1 (`sd-server`),
//! - Generate an additional (or replacement) reference image for an existing art style,
//! - Import existing picture files (or Gallery pictures) as reference images for a new or existing art style.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::settings::{FastWay, Recipe, SetModel};
use artlab_core::styles::{self, ArtStyle, DEFAULT_REF_SUBJECTS, MAX_REFS, StyleRef, StyleRefSource};
use artlab_core::{AssetId, Library, Settings};
use artlab_engines::catalog::{QwenImageFiles, Resolved, SD_VULKAN};
use artlab_engines::process::Cancelled;
use artlab_engines::sd_server::{self, ImageRequest, JobStatus, Lora, Preview, ServerConfig};
use chrono::Local;
use tokio_util::sync::CancellationToken;

use super::image_studio::{self, CFG_SCALE, DRAFT_STEPS, Studio, TURBO_CFG, TURBO_STEPS, fit_pixels, lora_dir};
use super::{On, ready};

pub const CREATING_STYLE: &str = "Generating art style";
pub const ADDING_STYLE_REF: &str = "Generating style reference";
pub const IMPORTING_STYLE: &str = "Importing style reference";

/// Default square size for generated art style reference images (1 MP).
pub const DEFAULT_REF_SIZE: u32 = 1024;

/// Build the Qwen-Image 2.1 prompt for one generated style reference image.
pub fn ref_generation_prompt(style_description: &str, subject: &str) -> String {
    let subj = subject.trim().trim_end_matches('.');
    let desc = style_description.trim().trim_end_matches('.');
    match (subj.is_empty(), desc.is_empty()) {
        (true, true) => String::new(),
        (false, true) => subj.to_string(),
        (true, false) => desc.to_string(),
        (false, false) => format!("{subj}, {desc}"),
    }
}

/// Job to create a new saved art style with 1..=[`MAX_REFS`] generated reference images.
#[derive(Debug, Clone)]
pub struct StyleCreateJob {
    /// Style name (derived from `description` when empty).
    pub name: String,
    /// Optional category (`Illustration`, `Painting`, `Comic & Anime`, `Print & Ink`, `Retro & 3D`, or `Custom`).
    pub category: String,
    /// Visual style description (medium, brushwork, palette, lighting, texture).
    pub description: String,
    /// Optional style-specific negative prompt.
    pub negative: String,
    /// Optional user notes.
    pub notes: String,
    /// Showcase subjects to draw (1..=4). Empty entries fall back to [`DEFAULT_REF_SUBJECTS`].
    pub subjects: Vec<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub turbo: bool,
    pub seed: Option<u64>,
    pub loras: Vec<Lora>,
    pub set: Option<String>,
}

impl Default for StyleCreateJob {
    fn default() -> Self {
        Self {
            name: String::new(),
            category: String::new(),
            description: String::new(),
            negative: String::new(),
            notes: String::new(),
            subjects: DEFAULT_REF_SUBJECTS[..1].iter().map(|s| (*s).to_string()).collect(),
            width: DEFAULT_REF_SIZE,
            height: DEFAULT_REF_SIZE,
            steps: DRAFT_STEPS,
            cfg_scale: CFG_SCALE,
            turbo: false,
            seed: None,
            loras: Vec::new(),
            set: None,
        }
    }
}

/// Job to generate one additional (or replacement) reference image for an existing saved art style.
#[derive(Debug, Clone)]
pub struct StyleAddRefJob {
    pub style_id: String,
    /// Subject to render in this style (empty: picks a default showcase subject).
    pub subject: String,
    /// When `Some(i)`, regenerates `refs[i]` in place instead of appending a new reference.
    pub replace_index: Option<usize>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub turbo: bool,
    pub seed: Option<u64>,
    pub loras: Vec<Lora>,
    pub set: Option<String>,
}

impl Default for StyleAddRefJob {
    fn default() -> Self {
        Self {
            style_id: String::new(),
            subject: String::new(),
            replace_index: None,
            width: DEFAULT_REF_SIZE,
            height: DEFAULT_REF_SIZE,
            steps: DRAFT_STEPS,
            cfg_scale: CFG_SCALE,
            turbo: false,
            seed: None,
            loras: Vec::new(),
            set: None,
        }
    }
}

/// Job to import one or more existing images as a new art style or as extra references of an existing style.
#[derive(Debug, Clone)]
pub struct StyleImportJob {
    /// Style name when creating a new style (ignored when `into_style_id` is `Some`).
    pub name: String,
    pub category: String,
    pub description: String,
    pub negative: String,
    pub notes: String,
    /// `(source_path, optional_source_asset_id, subject_label)`.
    pub sources: Vec<(PathBuf, Option<AssetId>, String)>,
    /// When `Some(id)`, appends imported refs into that existing art style instead of creating a new style.
    pub into_style_id: Option<String>,
}

struct DirCleanupGuard {
    dir: Option<PathBuf>,
}

impl DirCleanupGuard {
    fn new(dir: PathBuf) -> Self {
        Self { dir: Some(dir) }
    }
    fn disarm(&mut self) {
        self.dir = None;
    }
}

impl Drop for DirCleanupGuard {
    fn drop(&mut self) {
        if let Some(d) = &self.dir {
            std::fs::remove_dir_all(d).ok();
        }
    }
}

struct ResolvedStyleServer {
    set_name: String,
    recipe: Recipe,
    files: QwenImageFiles,
    fast_lora: Option<Lora>,
    tae: Option<PathBuf>,
    lora_dir: Option<PathBuf>,
}

fn resolve_server(r: &Resolved, s: &Settings, set: Option<&str>, turbo: bool) -> Result<ResolvedStyleServer> {
    let r = r.with_set(SetModel::QwenImage, set);
    let set_name = r.set(SetModel::QwenImage).name.clone();
    let recipe = r.recipe(SetModel::QwenImage);
    let mut files = r.qwen_image().map_err(|missing| {
        anyhow::anyhow!("Art styles need Qwen-Image 2.1's files ({set_name}): {}. Set them in Setup › Image.", missing.join("; "))
    })?;
    let mut fast_lora = None;
    let ldir = lora_dir(s, &r);
    if turbo {
        match &recipe.fast.way {
            Some(FastWay::Turbo) | None => {
                files.diffusion = r.qwen_turbo().context("Fast needs Qwen-Image 2.1 Turbo: install it in Setup.")?;
            }
            Some(FastWay::Lora { file, strength }) => {
                let dir = ldir.as_ref().context("Fast in this set uses a LoRA: set the LoRA folder in Setup › Image.")?;
                let rel = file.strip_prefix(dir).map_err(|_| {
                    anyhow::anyhow!("The set's Fast LoRA {} has to be in the LoRA folder {}.", file.display(), dir.display())
                })?;
                ensure!(file.is_file(), "The set's Fast LoRA {} isn't there.", file.display());
                fast_lora = Some(Lora { path: rel.to_string_lossy().into_owned(), multiplier: *strength });
            }
            Some(FastWay::BuiltIn) => {}
        }
    }
    ready(&r.sd_server, "sd-server (stable-diffusion.cpp)")?;
    Ok(ResolvedStyleServer { set_name, recipe, files, fast_lora, tae: r.taeqi(), lora_dir: ldir })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ref_request(
    prompt: String,
    negative: &str,
    width: u32,
    height: u32,
    steps: u32,
    cfg_scale: f32,
    turbo: bool,
    seed: u64,
    loras: &[Lora],
    fast_lora: &Option<Lora>,
    recipe: &Recipe,
    has_tae: bool,
) -> ImageRequest {
    let (w, h) = if width == 0 || height == 0 { (DEFAULT_REF_SIZE, DEFAULT_REF_SIZE) } else { (width, height) };
    let (w, h) = fit_pixels(w, h);
    let mut all_loras = loras.to_vec();
    if let Some(fl) = fast_lora {
        all_loras.push(fl.clone());
    }
    let mut req = ImageRequest {
        prompt,
        negative_prompt: if turbo || cfg_scale <= 1.0 { String::new() } else { negative.trim().to_string() },
        width: w,
        height: h,
        steps: steps.clamp(1, 60),
        cfg_scale: cfg_scale.clamp(0.0, 20.0),
        sampler: "euler".into(),
        seed,
        batch: 1,
        strength: 1.0,
        loras: all_loras,
        vae_tiling: (w as u64) * (h as u64) > sd_server::TILE_ABOVE,
        preview: if has_tae { Preview::Tae } else { Preview::Proj },
        ..Default::default()
    };
    let draw = if turbo { &recipe.fast.draw } else { &recipe.standard };
    if let Some(sampler) = &draw.sampler {
        req.sampler = sampler.clone();
    }
    if turbo {
        req.steps = draw.steps.unwrap_or(TURBO_STEPS);
        req.cfg_scale = draw.guidance.unwrap_or(TURBO_CFG);
        let is_turbo = matches!(recipe.fast.way, Some(FastWay::Turbo) | None);
        if is_turbo && req.steps == TURBO_STEPS {
            req.custom_sigmas = sd_server::TURBO_SIGMAS.to_vec();
        }
    }
    if let Some(sigmas) = draw.sigmas.as_ref().filter(|s| s.len() > 1) {
        req.custom_sigmas = sigmas.clone();
    }
    req
}

fn save_png_atomic(img: &image::RgbaImage, out_path: &Path) -> Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    let tmp = out_path.with_extension(format!("png.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let res = img
        .save_with_format(&tmp, image::ImageFormat::Png)
        .map_err(anyhow::Error::from)
        .and_then(|_| std::fs::rename(&tmp, out_path).map_err(anyhow::Error::from));
    if let Err(e) = res {
        std::fs::remove_file(&tmp).ok();
        return Err(e).with_context(|| format!("saving {}", out_path.display()));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_generated_ref(
    out_path: &Path,
    png: &[u8],
    style_id: &str,
    subject: &str,
    req: &ImageRequest,
    resolved: &ResolvedStyleServer,
    turbo: bool,
    seconds: Option<f32>,
) -> Result<()> {
    let img = image::load_from_memory(png).context("reading generated style reference image")?.to_rgba8();
    let (w, h) = img.dimensions();
    save_png_atomic(&img, out_path)?;
    let settings = serde_json::json!({
        "tool": "style_ref",
        "style_id": style_id,
        "subject": subject,
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt,
        "width": w,
        "height": h,
        "steps": req.steps,
        "cfg_scale": req.cfg_scale,
        "sampler": req.sampler,
        "seed": req.seed,
        "loras": req.loras.iter().map(|l| serde_json::json!({ "file": l.path, "strength": l.multiplier })).collect::<Vec<_>>(),
        "picture_model": if turbo && matches!(resolved.recipe.fast.way, Some(FastWay::Turbo) | None) { "Qwen-Image 2.1 Turbo" } else { "Qwen-Image 2.1" },
        "turbo": turbo,
        "model_set": resolved.set_name,
    });
    let mut rec = Record::new(
        "style_ref",
        "stable-diffusion.cpp sd-server",
        FileRef::of(out_path)?,
        &["qwen-image-2.1", "stable-diffusion.cpp"],
        settings,
    );
    rec.engine_version = Some(SD_VULKAN.version.into());
    rec.models = image_studio::models(&resolved.files, false);
    for l in &req.loras {
        rec.models.push(ModelFile { role: "LoRA".into(), file: l.path.clone(), sha256: None });
    }
    rec.seconds = seconds.map(f64::from);
    rec.write()?;
    Ok(())
}

/// Generate a brand new saved art style with 1..=[`MAX_REFS`] generated reference images.
#[allow(clippy::too_many_arguments)]
pub async fn run_create(
    studio: &mut Studio,
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &StyleCreateJob,
    on: On<'_>,
    on_preview: &mut (dyn FnMut(u32, Vec<u8>) + Send),
    cancel: &CancellationToken,
) -> Result<ArtStyle> {
    let desc = job.description.trim();
    ensure!(!desc.is_empty(), "Describe the art style first.");
    let subjects: Vec<String> = if job.subjects.is_empty() {
        DEFAULT_REF_SUBJECTS[..1].iter().map(|s| (*s).to_string()).collect()
    } else {
        job.subjects
            .iter()
            .take(MAX_REFS)
            .enumerate()
            .map(|(i, sub)| {
                let t = sub.trim();
                if t.is_empty() { DEFAULT_REF_SUBJECTS[i % DEFAULT_REF_SUBJECTS.len()].to_string() } else { t.to_string() }
            })
            .collect()
    };
    let resolved = resolve_server(r, s, job.set.as_deref(), job.turbo)?;
    let name = if job.name.trim().is_empty() { styles::default_name(desc) } else { job.name.trim().chars().take(60).collect() };
    let id = styles::new_id(lib, &name);
    let dir = styles::target_dir(lib, &id)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut guard = DirCleanupGuard::new(dir.clone());

    let base_seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let config = ServerConfig {
        sd_server: r.sd_server.clone(),
        files: resolved.files.clone(),
        lora_dir: resolved.lora_dir.clone(),
        tae: resolved.tae.clone(),
        port: sd_server::free_port()?,
    };
    let server_log = lib.logs().join("sd-server.log");
    let server = studio.server(config, &server_log, on, cancel).await?;

    let total = subjects.len();
    let mut refs = Vec::with_capacity(total);
    for (idx, subject) in subjects.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }
        let prompt = ref_generation_prompt(desc, subject);
        let seed = base_seed.wrapping_add(idx as u64);
        let req = build_ref_request(
            prompt.clone(),
            &job.negative,
            job.width,
            job.height,
            job.steps,
            job.cfg_scale,
            job.turbo,
            seed,
            &job.loras,
            &resolved.fast_lora,
            &resolved.recipe,
            resolved.tae.is_some(),
        );
        let mut last_preview = 0;
        let done: JobStatus = server
            .generate(&req, cancel, |j| {
                let mut p = j.progress.clone();
                let frac = p.fraction.map(|f| (idx as f32 + f.clamp(0.0, 1.0)) / total as f32);
                p.phase = if total > 1 { format!("Reference {} of {} · {}", idx + 1, total, p.phase) } else { p.phase };
                p.fraction = frac;
                on(p);
                if let Some((step, png)) = &j.preview
                    && *step != last_preview
                {
                    last_preview = *step;
                    on_preview((idx as u32) * 1000 + *step, png.clone());
                }
            })
            .await?;
        let png = done.images.into_iter().next().context("Qwen-Image 2.1 finished without a reference picture.")?;
        let filename = styles::next_ref_filename(&dir, &refs);
        let out_path = dir.join(&filename);
        let id_c = id.clone();
        let subj_c = subject.clone();
        let req_c = req.clone();
        let set_name = resolved.set_name.clone();
        let turbo = job.turbo;
        let seconds = done.seconds;
        let resolved_for_write = ResolvedStyleServer {
            set_name: set_name.clone(),
            recipe: resolved.recipe.clone(),
            files: resolved.files.clone(),
            fast_lora: resolved.fast_lora.clone(),
            tae: resolved.tae.clone(),
            lora_dir: resolved.lora_dir.clone(),
        };
        tokio::task::spawn_blocking(move || {
            write_generated_ref(&out_path, &png, &id_c, &subj_c, &req_c, &resolved_for_write, turbo, seconds)
        })
        .await??;

        refs.push(StyleRef {
            file: filename,
            subject: subject.clone(),
            source: StyleRefSource::Generated { prompt, seed, turbo, model_set: set_name },
            created: Local::now(),
        });
    }

    let style = ArtStyle {
        id,
        name,
        category: job.category.trim().to_string(),
        created: Local::now(),
        description: desc.to_string(),
        negative: job.negative.trim().to_string(),
        notes: job.notes.trim().to_string(),
        refs,
        hidden: lib.hides_new(),
        builtin: false,
    };
    styles::write_style(&dir, &style)?;
    guard.disarm();
    Ok(style)
}

/// Generate one additional (or replacement) reference image for an existing saved art style.
#[allow(clippy::too_many_arguments)]
pub async fn run_add_ref(
    studio: &mut Studio,
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &StyleAddRefJob,
    on: On<'_>,
    on_preview: &mut (dyn FnMut(u32, Vec<u8>) + Send),
    cancel: &CancellationToken,
) -> Result<ArtStyle> {
    let dir = styles::find_dir(lib, &job.style_id).with_context(|| format!("art style {:?} not found", job.style_id))?;
    let mut style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(styles::META_FILE))?)?;
    ensure!(!style.description.trim().is_empty(), "Add a style description before generating a reference image.");
    if let Some(idx) = job.replace_index {
        ensure!(idx < style.refs.len(), "Reference index {} out of range.", idx + 1);
    } else {
        ensure!(style.refs.len() < MAX_REFS, "An art style holds at most {MAX_REFS} reference images.");
    }
    let subject = if !job.subject.trim().is_empty() {
        job.subject.trim().to_string()
    } else if let Some(idx) = job.replace_index
        && !style.refs[idx].subject.trim().is_empty()
    {
        style.refs[idx].subject.trim().to_string()
    } else {
        // Pick the first default showcase subject not already used by this style.
        DEFAULT_REF_SUBJECTS
            .iter()
            .find(|cand| !style.refs.iter().any(|r| r.subject.eq_ignore_ascii_case(cand)))
            .copied()
            .unwrap_or(DEFAULT_REF_SUBJECTS[style.refs.len() % DEFAULT_REF_SUBJECTS.len()])
            .to_string()
    };

    let resolved = resolve_server(r, s, job.set.as_deref(), job.turbo)?;
    let seed = job.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let prompt = ref_generation_prompt(&style.description, &subject);
    let req = build_ref_request(
        prompt.clone(),
        &style.negative,
        job.width,
        job.height,
        job.steps,
        job.cfg_scale,
        job.turbo,
        seed,
        &job.loras,
        &resolved.fast_lora,
        &resolved.recipe,
        resolved.tae.is_some(),
    );
    let config = ServerConfig {
        sd_server: r.sd_server.clone(),
        files: resolved.files.clone(),
        lora_dir: resolved.lora_dir.clone(),
        tae: resolved.tae.clone(),
        port: sd_server::free_port()?,
    };
    let server_log = lib.logs().join("sd-server.log");
    let server = studio.server(config, &server_log, on, cancel).await?;
    let mut last_preview = 0;
    let done: JobStatus = server
        .generate(&req, cancel, |j| {
            on(j.progress.clone());
            if let Some((step, png)) = &j.preview
                && *step != last_preview
            {
                last_preview = *step;
                on_preview(*step, png.clone());
            }
        })
        .await?;
    let png = done.images.into_iter().next().context("Qwen-Image 2.1 finished without a reference picture.")?;

    // Re-read style.json in case it was renamed/edited while queued.
    style = serde_json::from_str(&std::fs::read_to_string(dir.join(styles::META_FILE))?)?;
    let filename = match job.replace_index {
        Some(idx) if idx < style.refs.len() => style.refs[idx].file.clone(),
        _ => {
            ensure!(style.refs.len() < MAX_REFS, "An art style holds at most {MAX_REFS} reference images.");
            styles::next_ref_filename(&dir, &style.refs)
        }
    };
    let out_path = dir.join(&filename);
    let id_c = style.id.clone();
    let subj_c = subject.clone();
    let req_c = req.clone();
    let set_name = resolved.set_name.clone();
    let turbo = job.turbo;
    let seconds = done.seconds;
    tokio::task::spawn_blocking(move || write_generated_ref(&out_path, &png, &id_c, &subj_c, &req_c, &resolved, turbo, seconds)).await??;

    let new_ref = StyleRef {
        file: filename,
        subject,
        source: StyleRefSource::Generated { prompt, seed, turbo, model_set: set_name },
        created: Local::now(),
    };
    match job.replace_index {
        Some(idx) if idx < style.refs.len() => style.refs[idx] = new_ref,
        _ => style.refs.push(new_ref),
    }
    styles::write_style(&dir, &style)?;
    Ok(style)
}

/// Import one or more picture files as a new art style (or append them to an existing style), off the Tokio worker.
pub async fn run_import(lib: &Library, job: &StyleImportJob, cancel: &CancellationToken) -> Result<ArtStyle> {
    ensure!(!job.sources.is_empty(), "Pick at least one picture to import.");
    let lib = lib.clone();
    let job = job.clone();
    let cancel = cancel.clone();
    tokio::task::spawn_blocking(move || -> Result<ArtStyle> {
        for (src, _, _) in &job.sources {
            ensure!(src.is_file(), "Reference image not found: {}", src.display());
        }
        let (dir, mut style, mut guard) = if let Some(existing_id) = &job.into_style_id {
            let dir = styles::find_dir(&lib, existing_id).with_context(|| format!("art style {existing_id:?} not found"))?;
            let style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(styles::META_FILE))?)?;
            ensure!(
                style.refs.len() + job.sources.len() <= MAX_REFS,
                "An art style holds at most {MAX_REFS} reference images (this style already has {}).",
                style.refs.len()
            );
            (dir, style, None)
        } else {
            ensure!(job.sources.len() <= MAX_REFS, "An art style holds at most {MAX_REFS} reference images.");
            let fallback_name = job
                .sources
                .first()
                .and_then(|(p, _, _)| p.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")))
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| styles::default_name(&job.description));
            let name = if job.name.trim().is_empty() { fallback_name } else { job.name.trim().chars().take(60).collect() };
            let id = styles::new_id(&lib, &name);
            let dir = styles::target_dir(&lib, &id)?;
            std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
            let style = ArtStyle {
                id,
                name,
                category: job.category.trim().to_string(),
                created: Local::now(),
                description: job.description.trim().to_string(),
                negative: job.negative.trim().to_string(),
                notes: job.notes.trim().to_string(),
                refs: Vec::new(),
                hidden: lib.hides_new(),
                builtin: false,
            };
            (dir.clone(), style, Some(DirCleanupGuard::new(dir)))
        };

        for (src, from_asset, subject) in &job.sources {
            if cancel.is_cancelled() {
                bail!(Cancelled);
            }
            let img = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?.to_rgba8();
            let (w, h) = img.dimensions();
            ensure!(w > 0 && h > 0, "Reference image {} is empty.", src.display());
            let filename = styles::next_ref_filename(&dir, &style.refs);
            let out_path = dir.join(&filename);
            save_png_atomic(&img, &out_path)?;
            let orig_name = src.file_name().map(|n| n.to_string_lossy().into_owned());
            let subj = if subject.trim().is_empty() {
                orig_name.as_deref().unwrap_or("Imported reference").to_string()
            } else {
                subject.trim().to_string()
            };
            let mut rec = Record::new(
                "style_ref",
                "import",
                FileRef::of(&out_path)?,
                &[],
                serde_json::json!({
                    "tool": "style_import",
                    "style_id": style.id,
                    "subject": subj,
                    "width": w,
                    "height": h,
                }),
            );
            rec.inherit_licences(src);
            rec.inputs.push(FileRef::of(src)?);
            rec.write()?;
            style.refs.push(StyleRef {
                file: filename,
                subject: subj,
                source: StyleRefSource::Imported { original_file: orig_name, from_asset: from_asset.clone() },
                created: Local::now(),
            });
        }
        styles::write_style(&dir, &style)?;
        if let Some(g) = guard.as_mut() {
            g.disarm();
        }
        Ok(style)
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_prompt_combines_subject_and_style() {
        assert_eq!(ref_generation_prompt("warm gouache painting.", "a harbour cottage."), "a harbour cottage, warm gouache painting");
        assert_eq!(ref_generation_prompt("oil impasto", ""), "oil impasto");
    }

    #[test]
    fn build_ref_request_respects_turbo_and_negative() {
        let recipe = SetModel::QwenImage.base_recipe();
        let std_req = build_ref_request("fox, ink".into(), "photo", 1024, 1024, 20, 4.0, false, 7, &[], &None, &recipe, true);
        assert_eq!((std_req.width, std_req.height, std_req.steps, std_req.cfg_scale), (1024, 1024, 20, 4.0));
        assert_eq!(std_req.negative_prompt, "photo");
        assert!(std_req.custom_sigmas.is_empty());
        assert_eq!(std_req.preview, Preview::Tae);

        let fast_req = build_ref_request("fox, ink".into(), "photo", 1024, 1024, 20, 4.0, true, 7, &[], &None, &recipe, false);
        assert_eq!((fast_req.steps, fast_req.cfg_scale, fast_req.custom_sigmas.len()), (TURBO_STEPS, TURBO_CFG, 9));
        assert!(fast_req.negative_prompt.is_empty());
        assert_eq!(fast_req.preview, Preview::Proj);
    }

    #[tokio::test]
    async fn import_creates_style_and_appends_ref() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let p1 = dir.path().join("a.png");
        let p2 = dir.path().join("b.png");
        image::RgbaImage::from_pixel(32, 32, image::Rgba([100, 120, 140, 255])).save(&p1).unwrap();
        image::RgbaImage::from_pixel(48, 32, image::Rgba([200, 80, 60, 255])).save(&p2).unwrap();
        let cancel = CancellationToken::new();

        let created = run_import(
            &lib,
            &StyleImportJob {
                name: "Painterly Blue".into(),
                category: "Painting".into(),
                description: "soft impasto brushwork in indigo".into(),
                negative: "3D render".into(),
                notes: "test".into(),
                sources: vec![(p1, None, "sky study".into())],
                into_style_id: None,
            },
            &cancel,
        )
        .await
        .unwrap();
        assert_eq!(created.name, "Painterly Blue");
        assert_eq!(created.refs.len(), 1);
        assert_eq!(created.refs[0].file, "ref-1.png");

        let updated = run_import(
            &lib,
            &StyleImportJob {
                name: String::new(),
                category: String::new(),
                description: String::new(),
                negative: String::new(),
                notes: String::new(),
                sources: vec![(p2, None, "sunset study".into())],
                into_style_id: Some(created.id.clone()),
            },
            &cancel,
        )
        .await
        .unwrap();
        assert_eq!(updated.refs.len(), 2);
        assert_eq!(updated.refs[1].file, "ref-2.png");
        let (_, paths) = styles::resolve(&lib, &created.id, false).unwrap();
        assert_eq!(paths.len(), 2);
    }
}
