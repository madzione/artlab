//! The Model step's second engine (docs/model-and-refine.md#the-chain): one picture → VecShape (the coarse shape) → Direct3D-V3
//! (fine geometry, upstream's cascade up to 1024 or 1536) → placed under pixal3d's gauge camera so Pixel Match, Refine
//! detail and Texture find the picture where a Pixal3D model has it (docs/model-and-refine.md#vecshape--direct3d-v3) → UVs → painted by
//! UltraTex (docs/textures.md). A version of the Model step like Pixal3D's, without Pixal3D's own data: no Quick finish and no Skins (both
//! need it), and one picture only (four-view builds stay Pixal3D's).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::settings::{ImageModel, ModelEngine, ModelRes};
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::catalog::{D3V3_ENGINE, Resolved};
use artlab_engines::d3v3;
use artlab_engines::process::Control;
use artlab_engines::ultratex;
use artlab_geo::glb::{EmbeddedImage, Glb, TexturedGlb};
use artlab_geo::mesh::PolyMesh;
use artlab_geo::picture_fit;
use tokio_util::sync::CancellationToken;

use super::{On, check, cpu, engine, input, ready, scaled, texture};
use crate::RunOptions;

/// Below this overlap of the model's outline with the picture's, the gauge camera isn't saved: Pixel Match would paint
/// the picture onto the wrong places, so Game-ready then runs without it.
pub const MIN_OUTLINE: f64 = 0.8;

/// The colour atlas of these models: Pixal3D's at full detail (docs/model-and-refine.md#unwrapping-large-meshes).
pub const ATLAS: u32 = 4096;

/// The Direct3D-V3 stage a model at 3D detail `res` ends with (the 512 stage alone shows stair steps,
/// docs/model-and-refine.md#vecshape--direct3d-v3).
pub fn stage_for(res: u32) -> u32 {
    if res >= 1536 { 1536 } else { 1024 }
}

/// Whether `model` (or the model it was refined, painted or fixed from) came from VecShape + Direct3D-V3.
pub fn built_by_d3v3(model: &Path) -> bool {
    Record::read(model).is_some_and(|r| r.settings.get("engine").and_then(|v| v.as_str()) == Some(ModelEngine::D3v3.id()))
}

/// What a VecShape build runs besides VecShape (docs/model-and-refine.md#the-switches): Direct3D-V3's fine detail and UltraTex's paint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    pub detail: bool,
    pub paint: bool,
}

impl Parts {
    /// The run's choices, else the saved ones.
    pub fn of(s: &Settings, opts: &RunOptions) -> Self {
        Self { detail: opts.d3v3_detail.unwrap_or(s.model.vecshape_detail), paint: opts.d3v3_paint.unwrap_or(s.model.vecshape_paint) }
    }

    /// The engine's name for what runs.
    pub fn label(self) -> &'static str {
        if self.detail { "VecShape + Direct3D-V3" } else { "VecShape" }
    }

    /// Where each stage's progress lies (0..1): VecShape, the normal map, Direct3D-V3, placing, UltraTex. A part that
    /// doesn't run takes no room; the shares are those of an all-on build (docs/model-and-refine.md#the-switches).
    fn spans(self) -> [(f32, f32); 5] {
        let w = [12.0, if self.detail { 6.0 } else { 0.0 }, if self.detail { 44.0 } else { 0.0 }, 3.0, if self.paint { 35.0 } else { 0.0 }];
        let total: f32 = w.iter().sum();
        let mut at = 0.0;
        w.map(|x| {
            let s = (at / total, (at + x) / total);
            at += x;
            s
        })
    }
}

/// Whether VecShape and, as `parts` asks, Direct3D-V3 and UltraTex are there, else what to do.
pub fn engine_ready(r: &Resolved, parts: Parts) -> Result<()> {
    ready(&r.vecshape, D3V3_ENGINE.label)?;
    let missing = if parts.detail {
        ready(&r.d3v3, D3V3_ENGINE.label)?;
        d3v3::model_missing(&r.models_dir)
    } else {
        d3v3::vecshape_model_missing(&r.models_dir)
    };
    ensure!(missing.is_empty(), "{} is not ready (missing {}). Open Setup to install it.", parts.label(), missing.join(", "));
    if parts.paint {
        texture::ready_to_paint(r).context("VecShape models are painted by UltraTex (or build them unpainted: --paint off)")?;
    }
    Ok(())
}

/// Whether `model` (or the model it was refined, painted or fixed from) is a VecShape build. Those have no paint of
/// their own where no view reaches, only a fill from the paint around it (grey when left unpainted), so Texture fills
/// those places again from the new paint; an old fill kept as if it were paint stayed whatever the seed
/// (docs/model-and-refine.md#vecshape--direct3d-v3).
pub fn unseen_is_filled(model: &Path) -> bool {
    Record::read(model).is_some_and(|r| r.settings.get("engine").and_then(|v| v.as_str()) == Some(ModelEngine::D3v3.id()))
}

fn jpeg(img: image::DynamicImage) -> Result<EmbeddedImage> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&img.to_rgb8())?;
    Ok(EmbeddedImage { bytes: out.into_inner(), mime: "image/jpeg" })
}

fn append_log(log: &Path, line: &str) {
    use std::io::Write;
    std::fs::OpenOptions::new().append(true).create(true).open(log).and_then(|mut f| f.write_all(line.as_bytes())).ok();
}

/// Upstream's prompt for the normal map Direct3D-V3 reads (Direct3D-V3 `assets/prompt_normal.txt`, MIT).
const NORMAL_PROMPT: &str = include_str!("d3v3_prompt_normal.txt");

/// The pixels Qwen-Image 2.1 draws the normal map at (the Image studio's Edit size, docs/image-studio.md#engine).
const NORMAL_PIXELS: u64 = 1024 * 1024;

/// The file the normal map is kept as, beside the model.
pub const NORMAL_FILE: &str = "reference-normal.png";

/// `cut` composited over white, as upstream gives Qwen-Image its picture.
fn on_white(cut: &image::RgbaImage) -> image::RgbImage {
    image::RgbImage::from_fn(cut.width(), cut.height(), |x, y| {
        let p = cut.get_pixel(x, y).0;
        let a = p[3] as u32;
        image::Rgb(std::array::from_fn(|i| ((p[i] as u32 * a + 255 * (255 - a) + 127) / 255) as u8))
    })
}

/// `drawn` at `cut`'s size with `cut`'s alpha: d3v3-cli crops its picture to the alpha, so the normal map is framed as
/// the cut-out is.
fn with_alpha_of(drawn: &image::RgbImage, cut: &image::RgbaImage) -> image::RgbaImage {
    let (w, h) = cut.dimensions();
    let drawn = if drawn.dimensions() == (w, h) {
        drawn.clone()
    } else {
        image::imageops::resize(drawn, w, h, image::imageops::FilterType::Lanczos3)
    };
    image::RgbaImage::from_fn(w, h, |x, y| {
        let [r, g, b] = drawn.get_pixel(x, y).0;
        image::Rgba([r, g, b, cut.get_pixel(x, y).0[3]])
    })
}

/// What Direct3D-V3 read: the normal map (written to `out`) or, without it, the colour picture.
pub(super) struct Reference {
    pub image: PathBuf,
    /// The record's `reference` entry.
    pub settings: serde_json::Value,
    /// Qwen-Image 2.1's files, when it drew the normal map.
    pub models: Vec<artlab_core::provenance::ModelFile>,
}

impl Reference {
    pub fn is_normal(&self) -> bool {
        !self.models.is_empty()
    }
}

/// A normal map of `picture` by Qwen-Image 2.1 Edit with upstream's prompt, for Direct3D-V3 to read in its place
/// (docs/model-and-refine.md#the-switches: a painted iris is no longer carved as a ring with a pit). Without Qwen-Image 2.1, or when it
/// fails, the colour picture as before; a stop still stops.
#[allow(clippy::too_many_arguments)]
pub(super) async fn reference(
    r: &Resolved,
    s: &Settings,
    picture: &Path,
    out: &Path,
    work: &Path,
    seed: u64,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Reference> {
    let plain = |why: String| Reference {
        image: picture.to_path_buf(),
        settings: serde_json::json!({ "kind": "picture", "why": why }),
        models: Vec::new(),
    };
    if let Err(missing) = r.qwen_image() {
        let why = format!("Qwen-Image 2.1 not found ({})", missing.join("; "));
        append_log(log, &format!("[artlab] {why}: Direct3D-V3 reads the colour picture\n"));
        return Ok(plain(why));
    }
    let t = std::time::Instant::now();
    let drawn = work.join("normal-drawn.png");
    let made = async {
        let q = r.recipe(artlab_core::settings::SetModel::QwenImage).standard;
        let qwen = (q.edit_steps.unwrap_or(s.edit.qwen_steps), q.guidance.unwrap_or(s.edit.qwen_cfg_scale));
        let ed = super::Editor::choose(r, s, ImageModel::QwenImage21, s.edit.qwen_steps, qwen)?;
        let cut = artlab_geo::picture::open(picture).with_context(|| format!("reading {}", picture.display()))?.to_rgba8();
        let source = work.join("normal-source.png");
        on_white(&cut).save(&source)?;
        let (w, h) = artlab_geo::studio::working_size(cut.width(), cut.height(), NORMAL_PIXELS);
        std::fs::remove_file(&drawn).ok();
        let req = ed.request(NORMAL_PROMPT.trim().to_string(), source, seed, drawn.clone(), w, h);
        super::run_sd(r, &req, log, on, cancel).await?;
        with_alpha_of(&artlab_geo::picture::open(&drawn)?.to_rgb8(), &cut).save(out)?;
        anyhow::Ok((ed, req))
    }
    .await;
    match made {
        Ok((ed, req)) => Ok(Reference {
            image: out.to_path_buf(),
            settings: serde_json::json!({
                "kind": "normal", "file": NORMAL_FILE, "edit_model": ed.name(), "steps": req.steps, "cfg_scale": req.cfg_scale,
                "size": [req.width, req.height], "seed": seed % (1 << 32), "seconds": t.elapsed().as_secs_f64(),
            }),
            models: ed.models(),
        }),
        Err(e) => {
            check(cancel)?;
            let why = format!("the normal map failed: {e:#}");
            tracing::warn!("{why}");
            append_log(log, &format!("[artlab] {why}; Direct3D-V3 reads the colour picture\n"));
            Ok(plain(why))
        }
    }
}

pub async fn run(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let parts = Parts::of(s, opts);
    engine_ready(r, parts)?;
    let picture = input(lib, asset, Step::Cutout)?;
    let res = ModelRes::check(opts.res.unwrap_or(s.model.res)).map_err(|e| anyhow::anyhow!(e))?;
    // Without Direct3D-V3 the shape is VecShape's own 512 grid, whatever the 3D detail.
    let stage = if parts.detail { stage_for(res) } else { d3v3::STAGES[0] };
    let faces = opts.refine_faces.unwrap_or(d3v3::FACES);
    ensure!(
        artlab_engines::hi3d::FACE_RANGE.contains(&faces),
        "{} makes {} to {} faces.",
        parts.label(),
        artlab_engines::hi3d::FACE_RANGE.start(),
        artlab_engines::hi3d::FACE_RANGE.end()
    );
    let view_px = if parts.paint { Some(texture::view_size(None)?) } else { None };
    let seed = opts.seed.unwrap_or(asset.seed);
    let started = std::time::Instant::now();
    let dir_rel = lib.next_version_path(asset, Step::Model, "");
    let dir = lib.abs(asset, &dir_rel);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let _work_guard = super::WorkDirGuard(work.clone());
    let log = dir.join("log.txt");
    let span = parts.spans();

    // 1. VecShape: the coarse shape from the cut-out (simplified to the faces asked when it is the model itself).
    let coarse = work.join("coarse.obj");
    let t0 = std::time::Instant::now();
    let mut done_faces = None;
    {
        let mut part = scaled(on, span[0].0, span[0].1);
        part(Progress::new("Reading the picture", Some(0.0)));
        let req = d3v3::ShapeRequest { image: picture.clone(), out: coarse.clone(), seed, faces: (!parts.detail).then_some(faces) };
        engine(&d3v3::shape_command(r, &req), &log, cancel, "vecshape-cli", |line| {
            if let Some((phase, f)) = d3v3::shape_progress(line) {
                part(Progress::new(phase, Some(f)));
            }
            if let Some(f) = d3v3::parse_done(line) {
                done_faces = Some(f);
            }
            Control::Continue
        })
        .await?;
    }
    ensure!(coarse.is_file(), "vecshape-cli finished without writing {}", coarse.display());
    let shape_seconds = t0.elapsed().as_secs_f64();
    check(cancel)?;

    // 2.–3. Direct3D-V3, from a normal map of the picture (upstream's own input, docs/model-and-refine.md#the-switches), up to the stage.
    let mut detail = None;
    let shape = if parts.detail {
        let normal = {
            let mut part = scaled(on, span[1].0, span[1].1);
            part(Progress::new("Drawing a normal map of the picture", Some(0.0)));
            let mut p = |pr: Progress| part(Progress { phase: format!("Normal map: {}", pr.phase), ..pr });
            reference(r, s, &picture, &dir.join(NORMAL_FILE), &work, seed, &log, &mut p, cancel).await?
        };
        check(cancel)?;
        let refined = work.join("refined.obj");
        let t1 = std::time::Instant::now();
        {
            let req =
                d3v3::RefineRequest { image: normal.image.clone(), mesh: coarse.clone(), out: refined.clone(), res: stage, seed, faces };
            let mut part = scaled(on, span[2].0, span[2].1);
            engine(&d3v3::refine_command(r, &req), &log, cancel, "d3v3-cli", |line| {
                if let Some((phase, f)) = d3v3::progress(line, stage) {
                    part(Progress::new(phase.replace("Refining the shape", "Adding detail"), Some(f)));
                }
                if let Some(f) = d3v3::parse_done(line) {
                    done_faces = Some(f);
                }
                Control::Continue
            })
            .await?;
        }
        ensure!(refined.is_file(), "d3v3-cli finished without writing {}", refined.display());
        detail = Some((t1.elapsed().as_secs_f64(), normal));
        check(cancel)?;
        refined
    } else {
        coarse.clone()
    };

    // 4. Placed under the gauge camera, unwrapped, a plain grey to paint over.
    on(Progress::new("Placing and unwrapping the model", Some(span[3].0)));
    let uv_glb = work.join("uv.glb");
    let views = dir.join("model.svviews");
    let drop_debris = !parts.detail;
    type PlaceAndUnwrap = (picture_fit::PictureFit, artlab_geo::refine::Atlas, bool, [f64; 2], Option<(usize, usize)>);
    let (fit, atlas, camera, secs, debris) = cpu(|| -> Result<PlaceAndUnwrap> {
        let cut = artlab_geo::picture::open(&picture).with_context(|| format!("reading {}", picture.display()))?.to_rgba8();
        let staged = artlab_geo::views::stage_front(&cut)?;
        let mut m = PolyMesh::read_obj(&shape)?;
        // d3v3-cli drops debris itself (--min-part); VecShape's own mesh is cleared of it here.
        let debris = drop_debris.then(|| m.drop_small_parts(d3v3::MIN_PART));
        let tris = m.triangles();
        let t = std::time::Instant::now();
        let fit = picture_fit::fit_into_picture(&mut m.positions, &tris, &staged)?;
        let fit_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let (low, atlas) = artlab_geo::refine::unwrap(&m, ATLAS)?;
        let uv_s = t.elapsed().as_secs_f64();
        let idx: Vec<u32> = low.triangles.iter().flatten().copied().collect();
        // Texels no view reaches stay a mid grey, not metal, fairly rough (glTF packing: G roughness, B metallic).
        let grey = image::RgbaImage::from_pixel(ATLAS, ATLAS, image::Rgba([128, 128, 128, 255]));
        let mr = image::RgbaImage::from_pixel(ATLAS, ATLAS, image::Rgba([255, 204, 0, 255]));
        let mut glb = Glb::from_textured(TexturedGlb {
            name: "model",
            positions: &low.positions,
            normals: &low.normals,
            tangents: None,
            uvs: &low.uvs,
            indices: &idx,
            base_color: Some(jpeg(image::DynamicImage::ImageRgba8(grey))?),
            metal_rough: Some(jpeg(image::DynamicImage::ImageRgba8(mr))?),
            normal_map: None,
            metallic: 1.0,
            roughness: 1.0,
        });
        glb.stamp(
            concat!("artlab ", env!("CARGO_PKG_VERSION")),
            &[
                (artlab_geo::frame::FRAME_KEY, serde_json::json!(artlab_geo::frame::FRAME_UPRIGHT)),
                ("artlab_engine", serde_json::json!(ModelEngine::D3v3.id())),
            ],
        );
        glb.write(&uv_glb)?;
        // The camera Pixel Match projects the picture through, when the outline agrees.
        let camera = fit.iou >= MIN_OUTLINE;
        if camera {
            let view = artlab_geo::views::RigView { azimuth: 0, image: staged, cam_to_world: fit.camera() };
            artlab_geo::views::write_rig(&views, &[view], picture_fit::FOV, 1.0)?;
        }
        Ok((fit, atlas, camera, [fit_s, uv_s], debris))
    })
    .context("placing the model")?;
    if let Some((kept, before)) = debris {
        append_log(&log, &format!("[artlab] parts under {:.2} % of the faces dropped: {kept} of {before} kept\n", 100.0 * d3v3::MIN_PART));
    }
    append_log(
        &log,
        &format!(
            "[artlab] placed in {:.1} s: turned {:.1}° (yaw), {:.1}° (pitch), scale {:.4}, offset {:?}, outline overlap {:.3}{}; UVs in {:.1} s: {} charts, xatlas atlas {}x{} after {} pack(s)\n",
            secs[0],
            fit.yaw,
            fit.pitch,
            fit.scale,
            fit.offset,
            fit.iou,
            if camera { "" } else { " (too low: no camera saved, Game-ready runs without Pixel Match)" },
            secs[1],
            atlas.charts,
            atlas.packed.0,
            atlas.packed.1,
            atlas.packs,
        ),
    );
    check(cancel)?;

    // 5. UltraTex paints it from the picture, or it stays grey to be painted later (Texture).
    let out = dir.join("model.glb");
    let painted = match view_px {
        Some(px) => Some(
            texture::paint(
                r,
                &uv_glb,
                &picture,
                &out,
                &work.join("paint"),
                px,
                ultratex::SEED,
                true,
                &mut scaled(on, span[4].0, 1.0),
                cancel,
            )
            .await?,
        ),
        None => {
            std::fs::rename(&uv_glb, &out).or_else(|_| std::fs::copy(&uv_glb, &out).map(|_| ()))?;
            None
        }
    };
    std::fs::remove_dir_all(&work).ok();

    let rel = |p: &Path| p.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| p.to_path_buf());
    let settings = serde_json::json!({
        "engine": ModelEngine::D3v3.id(),
        "seed": seed % (1 << 32), "res": res, "res_used": stage, "views": 1,
        "faces": done_faces, "target_faces": faces,
        "vecshape": { "seconds": shape_seconds, "colour_order": "bgr" },
        "d3v3": detail.as_ref().map(|(secs, normal)| serde_json::json!({
            "grids": d3v3::STAGES.iter().copied().filter(|g| *g <= stage).collect::<Vec<u32>>(), "seconds": secs,
            "min_part": d3v3::MIN_PART, "reference": normal.settings.clone(),
        })),
        "debris": debris.map(|(kept, before)| serde_json::json!({ "min_part": d3v3::MIN_PART, "parts": before, "kept": kept })),
        "place": { "scale": fit.scale, "offset": fit.offset, "yaw": fit.yaw, "pitch": fit.pitch, "outline_overlap": fit.iou, "camera": camera },
        "atlas": ATLAS,
        "uv": { "charts": atlas.charts, "packed": [atlas.packed.0, atlas.packed.1], "packs": atlas.packs },
        "texture": painted.as_ref().map(|p| p.json(&rel(&picture))),
        "painted": painted.is_some(),
    });
    let mut licences = vec!["vecshape", "pixal3d.cpp"];
    if parts.detail {
        licences.extend(["d3v3", "dinov3-vith16plus"]);
    }
    if painted.is_some() {
        licences.extend(texture::LICENCES);
    }
    let normal_models = match detail {
        Some((_, normal)) if normal.is_normal() => {
            licences.push("qwen-image-2.1");
            normal.models
        }
        _ => Vec::new(),
    };
    let what = format!(
        "artlab {} (d3v3.cpp){}",
        parts.label(),
        if painted.is_some() { ", painted by UltraTex (FLUX.2 [klein] base 9B, stable-diffusion.cpp)" } else { ", unpainted" }
    );
    let mut rec = Record::new("model", &what, FileRef::of(&out)?, &licences, settings);
    rec.engine_version = Some(D3V3_ENGINE.dir.into());
    rec.models.extend(normal_models);
    rec.inputs.push(FileRef::of(&picture)?);
    rec.inherit_licences(&picture);
    rec.seconds = Some(started.elapsed().as_secs_f64());
    rec.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(dir_rel.join("model.glb"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_follow_the_run_then_the_settings_and_share_the_progress() {
        let mut s = Settings::default();
        let all = Parts::of(&s, &RunOptions::default());
        assert_eq!(all, Parts { detail: true, paint: true });
        assert_eq!(all.label(), "VecShape + Direct3D-V3");
        s.model.vecshape_paint = false;
        assert_eq!(Parts::of(&s, &RunOptions::default()), Parts { detail: true, paint: false });
        let opts = RunOptions { d3v3_detail: Some(false), d3v3_paint: Some(true), ..Default::default() };
        let alone = Parts::of(&s, &opts);
        assert_eq!((alone, alone.label()), (Parts { detail: false, paint: true }, "VecShape"));

        // all on: the measured shares (VecShape 0–12 %, normal map –18 %, Direct3D-V3 –62 %, placing, paint 65–100 %)
        let sp = all.spans();
        for (got, want) in sp.iter().zip([(0.0, 0.12), (0.12, 0.18), (0.18, 0.62), (0.62, 0.65), (0.65, 1.0)]) {
            assert!((got.0 - want.0).abs() < 1e-6 && (got.1 - want.1).abs() < 1e-6, "{got:?} vs {want:?}");
        }
        // VecShape alone, grey: the parts that don't run take no room, the rest fills 0..1
        let sp = Parts { detail: false, paint: false }.spans();
        assert!((sp[0].0, sp[1].1 - sp[1].0, sp[2].1 - sp[2].0, sp[4].1 - sp[4].0) == (0.0, 0.0, 0.0, 0.0));
        assert!((sp[3].1 - 1.0).abs() < 1e-6 && (sp[0].1 - 0.8).abs() < 1e-6);
    }

    #[test]
    fn stage_follows_the_detail() {
        assert_eq!(stage_for(ModelRes::STANDARD), 1024);
        assert_eq!(stage_for(1280), 1024);
        assert_eq!(stage_for(ModelRes::HIGH), 1536);
    }

    #[test]
    fn normal_source_is_the_cutout_on_white() {
        let mut cut = image::RgbaImage::from_pixel(2, 1, image::Rgba([0, 0, 0, 0]));
        cut.put_pixel(1, 0, image::Rgba([0, 100, 200, 128]));
        let w = on_white(&cut);
        assert_eq!(w.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(w.get_pixel(1, 0).0, [127, 177, 227]);
    }

    #[test]
    fn normal_map_takes_the_cutouts_size_and_alpha() {
        let mut cut = image::RgbaImage::from_pixel(8, 6, image::Rgba([9, 9, 9, 255]));
        cut.put_pixel(0, 0, image::Rgba([9, 9, 9, 0]));
        let drawn = image::RgbImage::from_pixel(16, 12, image::Rgb([128, 128, 255]));
        let n = with_alpha_of(&drawn, &cut);
        assert_eq!(n.dimensions(), (8, 6));
        assert_eq!(n.get_pixel(0, 0).0, [128, 128, 255, 0]);
        assert_eq!(n.get_pixel(3, 3).0, [128, 128, 255, 255]);
    }

    #[test]
    fn normal_prompt_is_upstreams() {
        assert!(NORMAL_PROMPT.trim().starts_with("Produce a high-resolution RGB normal map"));
        assert!(NORMAL_PROMPT.trim().ends_with("no original reflection or image behind them."));
    }
}
