//! Texture (docs/textures.md): the current 3D model's base colour painted again by UltraTex (LoRAs on FLUX.2 [klein]
//! base 9B, run by stable-diffusion.cpp) from the asset's own picture, as a new version of the Model step. The
//! geometry and UVs stay; texels no view reaches (hidden surfaces) keep the old colour.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library};
use artlab_engines::Progress;
use artlab_engines::catalog::{Resolved, SD_VULKAN, ULTRATEX};
use artlab_engines::process::Control;
use artlab_engines::sd::{self, BackendWatch};
use artlab_engines::ultratex::{self, Dropped, LoraWatch, Task, TextureRequest};
use artlab_geo::glb::Glb;
use artlab_geo::pixel_match::PaintMesh;
use artlab_geo::ultratex::{Fit, NormalColours, TokenMask, frame_reference, grid, normal_views, on_white, texture_file};
use tokio_util::sync::CancellationToken;

use super::{On, check, cpu, engine, input, ready, scaled};
use crate::RunOptions;

/// The painted six views kept next to a textured model (to see what UltraTex drew): colour, and metal-roughness
/// (glTF packing: G = roughness, B = metallic).
pub const VIEWS_FILE: &str = "texture-views.png";
pub const MR_VIEWS_FILE: &str = "texture-metal-rough-views.png";

/// Whether `model` was made by Texture, and from which version (relative to the asset folder).
pub fn textured_from(model: &Path) -> Option<String> {
    Record::read(model)?.settings.get("textured_from")?.as_str().map(String::from)
}

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        if e.file_type()?.is_file() {
            std::fs::copy(e.path(), to.join(e.file_name()))?;
        }
    }
    Ok(())
}

/// One UltraTex pass (sd-cli) with progress, stopping on a CPU-only start or a LoRA that didn't apply. When the GPU
/// has no room for the model's working memory (other programs hold much of it), the pass runs once more with a
/// smaller GPU budget: the same picture, slower.
async fn paint_views(
    r: &Resolved,
    req: &TextureRequest,
    log: &Path,
    cancel: &CancellationToken,
    on: &mut (dyn FnMut(Progress) + Send),
    what: &str,
) -> Result<()> {
    let mut req = req.clone();
    loop {
        let mut backend = BackendWatch::default();
        let mut lora = LoraWatch::default();
        let mut no_room = false;
        let mut progress = sd::ProgressParser::default();
        let ran = engine(&ultratex::texture_command(r, &req), log, cancel, "The texture engine", |line| {
            if backend.feed(line) {
                return Control::Abort(sd::NO_GPU_HELP.into());
            }
            lora.feed(line);
            no_room |= ultratex::out_of_gpu_memory(line);
            if let Some(mut p) = progress.feed(line) {
                p.phase = p.phase.replace("Drawing", what).replace("Saving the picture", "Decoding the views");
                if p.phase == "Done" {
                    p.phase = format!("{what}: done");
                }
                on(p);
            }
            Control::Continue
        })
        .await;
        match ran {
            Err(_) if no_room && req.vram_gib > ultratex::VRAM_GIB_TIGHT => {
                check(cancel)?;
                on(Progress::new(format!("{what}: not enough GPU memory free, again with less (slower)"), None));
                req.vram_gib = ultratex::VRAM_GIB_TIGHT;
                continue;
            }
            Err(e) => return Err(e),
            Ok(()) => {}
        }
        lora.check()?;
        ensure!(req.output.is_file(), "The texture engine finished without writing {}", req.output.display());
        return check(cancel);
    }
}

/// What a paint did, for the record.
pub(super) struct Painted {
    pub view_px: u32,
    pub token_dropping: bool,
    pub steps: usize,
    pub seed: u64,
    pub metal_rough: bool,
    pub atlas_reached: f32,
    pub atlas_full: f32,
}

impl Painted {
    pub fn json(&self, picture: &Path) -> serde_json::Value {
        serde_json::json!({
            "engine": "UltraTex (albedo and metallic/roughness LoRAs) on FLUX.2 [klein] base 9B",
            "picture": picture,
            "view_px": self.view_px, "token_dropping": self.token_dropping, "steps": self.steps, "seed": self.seed,
            "metal_rough": self.metal_rough, "atlas_reached": self.atlas_reached, "atlas_full": self.atlas_full,
        })
    }
}

/// The licence keys of a model UltraTex painted.
pub(super) const LICENCES: [&str; 4] = ["ultratex", "flux2-klein-base-9b", "qwen3-8b", "stable-diffusion.cpp"];

/// Whether UltraTex can paint, else what to do.
pub(super) fn ready_to_paint(r: &Resolved) -> Result<()> {
    ready(&r.sd_ultratex, SD_VULKAN.label)?;
    let mut missing: Vec<String> = ULTRATEX.missing(&r.models_dir).into_iter().map(String::from).collect();
    missing.extend(ultratex::missing_made(&r.models_dir));
    ensure!(missing.is_empty(), "{} is not ready (missing {}). Open Setup to install it.", ULTRATEX.label, missing.join(", "));
    Ok(())
}

/// The view size for `asked` (None: 1024), or why it can't run.
pub(super) fn view_size(asked: Option<u32>) -> Result<u32> {
    let view_px = asked.unwrap_or(ultratex::VIEW_PX);
    ensure!(ultratex::VIEW_SIZES.contains(&view_px), "Textures come at {:?} pixels per view, not {view_px}.", ultratex::VIEW_SIZES);
    Ok(view_px)
}

/// Paint `src` (a GLB with UVs) from `picture` with UltraTex into `out`, working in `work` (left behind for the caller to
/// remove); the six painted views are kept beside `out` ([`VIEWS_FILE`], [`MR_VIEWS_FILE`]). Logs go to `dir`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn paint(
    r: &Resolved,
    src: &Path,
    picture: &Path,
    out: &Path,
    work: &Path,
    view_px: u32,
    seed: u64,
    fill: bool,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Painted> {
    let dir = out.parent().context("no folder for the painted model")?;
    std::fs::create_dir_all(work)?;
    let log = dir.join("log.txt");
    // 1. What UltraTex is conditioned on: the model's world normals in the six views, and the picture.
    on(Progress::new("Rendering the model's normals", Some(0.0)));
    let req = TextureRequest {
        normals: work.join("normals.png"),
        reference: work.join("reference.png"),
        output: work.join("albedo.png"),
        view_px,
        steps: ultratex::STEPS,
        seed,
        task: Task::Albedo,
        vram_gib: ultratex::VRAM_GIB,
        script: work.join("ultratex.dgl"),
        // Outside UltraTex's training sizes dropping darkens the paint, so 512 runs densely (docs/textures.md#dropping-the-background).
        dropped: ultratex::drops_tokens(view_px)
            .then(|| Dropped { masks: work.join("token-masks.txt"), kept: work.join("kept-tokens.png") }),
    };
    std::fs::write(&req.script, ultratex::DGL)?;
    let tokens = cpu(|| -> Result<usize> {
        let m = Glb::read(src)?.textured_mesh()?;
        let mesh = PaintMesh { positions: &m.positions, normals: &m.normals, uvs: &m.uvs, triangles: &m.triangles };
        let (_, rig) = Fit::positions(&mesh);
        let normals = normal_views(&mesh, &rig, view_px, NormalColours::default());
        on_white(&grid(&normals)).save(&req.normals)?;
        let cut = artlab_geo::picture::open(picture).with_context(|| format!("reading {}", picture.display()))?.to_rgba8();
        let framed = frame_reference(&cut, view_px);
        on_white(&framed).save(&req.reference)?;
        if let Some(d) = &req.dropped {
            // The target and the normal grid share the model's silhouettes.
            let (views, reference) = (TokenMask::of_views(&normals), TokenMask::of_alpha(&framed));
            std::fs::write(&d.masks, TokenMask::file_text(&[&views, &views, &reference]))?;
            views.picture().save(&d.kept)?;
            return Ok(2 * views.kept() + reference.kept());
        }
        Ok(0)
    })
    .context("rendering the model for UltraTex")?;
    if let Some(why) = ultratex::too_many_tokens(view_px, tokens) {
        // Nothing was made: no empty version folder stays behind.
        std::fs::remove_dir_all(work).ok();
        std::fs::remove_dir(dir).ok();
        bail!(why);
    }
    check(cancel)?;

    // 2. UltraTex paints the six views: colour, then metal and roughness.
    paint_views(r, &req, &log, cancel, &mut scaled(on, 0.03, 0.5), "Painting colour").await?;
    let mr_req = TextureRequest { output: work.join("metal-rough.png"), task: Task::MetalRough, ..req.clone() };
    paint_views(r, &mr_req, &dir.join("log-metal-rough.txt"), cancel, &mut scaled(on, 0.5, 0.95), "Painting metal and roughness").await?;

    // 3. Back onto the model.
    on(Progress::new("Painting the model", Some(0.96)));
    let painted = cpu(|| -> Result<artlab_geo::ultratex::Textured> {
        let albedo = artlab_geo::picture::open(&req.output)?.to_rgba8();
        let mr = artlab_geo::picture::open(&mr_req.output)?.to_rgba8();
        texture_file(src, out, &albedo, Some(&mr), ultratex::atlas_for(view_px), fill)
    })
    .context("painting the model from UltraTex's views")?;
    std::fs::rename(&req.output, dir.join(VIEWS_FILE))?;
    std::fs::rename(&mr_req.output, dir.join(MR_VIEWS_FILE))?;
    Ok(Painted {
        view_px,
        token_dropping: req.dropped.is_some(),
        steps: req.steps,
        seed: req.seed,
        metal_rough: painted.metal_rough.is_some(),
        atlas_reached: painted.base.reached,
        atlas_full: painted.base.full,
    })
}

pub async fn run(r: &Resolved, lib: &Library, asset: &Asset, opts: &RunOptions, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    ready_to_paint(r)?;
    let src = input(lib, asset, Step::Model)?;
    let views = src.with_extension("svviews");
    let picture = super::refine::refine_picture(lib, asset, &views)?;
    let view_px = view_size(opts.res)?;
    let started = std::time::Instant::now();
    let dir_rel = lib.next_version_path(asset, Step::Model, "");
    let dir = lib.abs(asset, &dir_rel);
    let work = dir.join("work");
    let out = dir.join("model.glb");
    // Where no view reaches, a VecShape build has only a fill: made again from the new paint, as its build did
    // (docs/model-and-refine.md#the-switches).
    let fill = super::d3v3_model::unseen_is_filled(&src);
    let painted = paint(r, &src, &picture, &out, &work, view_px, opts.seed.unwrap_or(ultratex::SEED), fill, on, cancel).await?;
    // The cameras and pictures are the source model's: the geometry is unchanged.
    if views.is_dir() {
        copy_dir(&views, &out.with_extension("svviews"))?;
    }
    if let Some(note) = Some(src.with_file_name("views.json")).filter(|p| p.is_file()) {
        std::fs::copy(note, dir.join("views.json"))?;
    }
    std::fs::remove_dir_all(&work).ok();

    let rec = Record::read(&src);
    let rel = |p: &Path| p.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| p.to_path_buf());
    let mut settings = rec.as_ref().map(|r| r.settings.clone()).filter(|v| v.is_object()).unwrap_or_else(|| serde_json::json!({}));
    if let Some(o) = settings.as_object_mut() {
        // the source model's own markers don't describe this version
        for k in ["hero_from", "fixed_from", "spots", "refined_from", "refine", "straightened_from", "straighten"] {
            o.remove(k);
        }
    }
    settings["textured_from"] = serde_json::json!(rel(&src));
    settings["texture"] = painted.json(&rel(&picture));
    if settings.get("painted").is_some() {
        settings["painted"] = serde_json::json!(true);
    }
    let mut prov = Record::new(
        "model",
        "artlab Texture (UltraTex on FLUX.2 [klein] base 9B, stable-diffusion.cpp)",
        FileRef::of(&out)?,
        &LICENCES,
        settings,
    );
    if let Some(old) = &rec {
        prov.inputs = old.inputs.clone();
        prov.models = old.models.clone();
    }
    prov.inputs.push(FileRef::of(&src)?);
    if !prov.inputs.iter().any(|f| f.path == picture) {
        prov.inputs.push(FileRef::of(&picture)?);
    }
    prov.inherit_licences(&src);
    prov.seconds = Some(started.elapsed().as_secs_f64());
    prov.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(dir_rel.join("model.glb"))
}
