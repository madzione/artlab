//! Refine detail (docs/model-and-refine.md#refine-detail): the current 3D model's geometry refined by Hi3D v1.0 (hi3d.cpp)
//! or Direct3D-V3 1.1 (d3v3.cpp) from the asset's own picture, put back into the model's frame and painted from the
//! model's own texture, as a new version of the Model step.
//! Game-ready, Fix a spot, Hero face and the rig work from it like from any model; Quick finish and Skins can't (they
//! need Pixal3D's own data, which a refined model doesn't have).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::settings::RefineEngine;
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::catalog::{D3V3_ENGINE, HI3D, HI3D_ENGINE, Resolved};
use artlab_engines::process::Control;
use artlab_engines::{d3v3, hi3d};
use artlab_geo::gameready::Source;
use artlab_geo::glb::{EmbeddedImage, Glb, TexturedGlb};
use artlab_geo::mesh::PolyMesh;
use tokio_util::sync::CancellationToken;

use super::{ModelDetail, On, check, cpu, engine, input, ready, scaled};
use crate::RunOptions;

/// The picture Hi3D is conditioned on. Hi3D only needs "a reference image of the same object" (no camera, any angle;
/// unseen parts are completed), so it is the asset's own cut-out: a ramen bowl seen from above shows its noodles,
/// where the model's drawn eye-level front (a four-view build's `view_000`) shows only the rim. Without a cut-out,
/// the first picture the model was built from (`input.png` for single view, `view_000.png` for four views).
pub(super) fn refine_picture(lib: &Library, asset: &Asset, views: &Path) -> Result<PathBuf> {
    if let Ok(cutout) = input(lib, asset, Step::Cutout) {
        return Ok(cutout);
    }
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(views.join("transforms.json")).context("the model's pictures")?)?;
    let first = meta["frames"][0]["file_path"].as_str().context("the model lists no pictures")?;
    let p = views.join(first);
    ensure!(p.is_file(), "The picture this 3D model was built from is missing ({})", p.display());
    Ok(p)
}

/// Whether `model` was made by Refine detail, and from which version (relative to the asset folder).
pub fn refined_from(model: &Path) -> Option<String> {
    Record::read(model)?.settings.get("refined_from")?.as_str().map(String::from)
}

fn jpeg(img: image::DynamicImage) -> Result<EmbeddedImage> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&img.to_rgb8())?;
    Ok(EmbeddedImage { bytes: out.into_inner(), mime: "image/jpeg" })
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

/// Whether `engine` is installed, else what to do.
pub fn engine_ready(r: &Resolved, engine: RefineEngine) -> Result<()> {
    match engine {
        RefineEngine::Hi3d => {
            ready(&r.hi3d, HI3D_ENGINE.label)?;
            let mut missing: Vec<String> = HI3D.missing(&r.models_dir).into_iter().map(String::from).collect();
            missing.extend(hi3d::missing_gguf(&r.models_dir).into_iter().map(String::from));
            ensure!(missing.is_empty(), "{} is not ready (missing {}). Open Setup to install it.", HI3D.label, missing.join(", "));
        }
        RefineEngine::D3v3 => {
            ready(&r.d3v3, D3V3_ENGINE.label)?;
            let missing = d3v3::missing(&r.models_dir);
            ensure!(missing.is_empty(), "Direct3D-V3 is not ready (missing {}). Open Setup to install it.", missing.join(", "));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// The engine the settings ask for, else the other one when only that is installed (Direct3D-V3 is the default since
/// docs/model-and-refine.md#the-switches; a studio without it keeps refining with Hi3D).
pub fn engine_or_fallback(r: &Resolved, wanted: RefineEngine) -> RefineEngine {
    if engine_ready(r, wanted).is_ok() {
        return wanted;
    }
    RefineEngine::ALL.into_iter().find(|e| engine_ready(r, *e).is_ok()).unwrap_or(wanted)
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    engine_choice: RefineEngine,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    engine_ready(r, engine_choice)?;
    let coarse_path = input(lib, asset, Step::Model)?;
    // No grid asked: the model's own detail, so the refine never comes out coarser than the model.
    let res = opts.res.filter(|r| *r > 0).unwrap_or_else(|| hi3d::grid_for(ModelDetail::of(&coarse_path).map_or(1024, |d| d.grid())));
    if !hi3d::RESOLUTIONS.contains(&res) {
        bail!("Refine detail runs at 512, 1024 or 1536.");
    }
    let faces = opts.refine_faces.unwrap_or(match engine_choice {
        RefineEngine::Hi3d => hi3d::FACES,
        RefineEngine::D3v3 => d3v3::FACES,
    });
    ensure!(hi3d::FACE_RANGE.contains(&faces), "Refine detail makes {} to {} faces.", hi3d::FACE_RANGE.start(), hi3d::FACE_RANGE.end());
    let views = coarse_path.with_extension("svviews");
    let picture = refine_picture(lib, asset, &views)?;
    let started = std::time::Instant::now();
    let dir_rel = lib.next_version_path(asset, Step::Model, "");
    let dir = lib.abs(asset, &dir_rel);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let _work_guard = super::WorkDirGuard(work.clone());
    let log = dir.join("log.txt");

    // 1. The coarse geometry as plain triangles for the engine.
    on(Progress::new("Preparing the model", Some(0.0)));
    let coarse_obj = work.join("coarse.obj");
    cpu(|| -> Result<()> {
        let m = Glb::read(&coarse_path)?.textured_mesh()?;
        PolyMesh::from_triangles(m.positions, &m.triangles).write_obj(&coarse_obj)
    })?;

    // 2. The engine at the target grid (Direct3D-V3: upstream's cascade, every stage up to it).
    let rec = Record::read(&coarse_path);
    let seed = opts.seed.or(rec.as_ref().and_then(|r| r.settings.get("seed")).and_then(|v| v.as_u64())).unwrap_or(asset.seed);
    let refined = work.join("refined.obj");
    let mut done: Option<(u64, Vec<u32>)> = None;
    let mut normal = None;
    let program = match engine_choice {
        RefineEngine::Hi3d => {
            let req = hi3d::RefineRequest { image: picture.clone(), mesh: coarse_obj, out: refined.clone(), res, seed, faces };
            let mut part = scaled(on, 0.01, 0.9);
            engine(&hi3d::refine_command(r, &req), &log, cancel, "hi3d.cpp", |line| {
                if let Some((phase, f)) = hi3d::progress(line) {
                    part(Progress::new(phase, Some(f)));
                }
                if let Some(d) = hi3d::parse_done(line) {
                    done = Some(d);
                }
                Control::Continue
            })
            .await?;
            "hi3d.cpp"
        }
        RefineEngine::D3v3 => {
            // A normal map of the picture, as in the VecShape + Direct3D-V3 Model engine (docs/model-and-refine.md#the-switches).
            let reference = {
                let mut part = scaled(on, 0.01, 0.08);
                let mut p = |pr: Progress| part(Progress { phase: format!("Normal map: {}", pr.phase), ..pr });
                let out = dir.join(super::d3v3_model::NORMAL_FILE);
                super::d3v3_model::reference(r, s, &picture, &out, &work, seed, &log, &mut p, cancel).await?
            };
            check(cancel)?;
            let req = d3v3::RefineRequest { image: reference.image.clone(), mesh: coarse_obj, out: refined.clone(), res, seed, faces };
            normal = Some(reference);
            let mut part = scaled(on, 0.08, 0.9);
            engine(&d3v3::refine_command(r, &req), &log, cancel, "d3v3.cpp", |line| {
                if let Some((phase, f)) = d3v3::progress(line, res) {
                    part(Progress::new(phase, Some(f)));
                }
                if let Some(f) = d3v3::parse_done(line) {
                    done = Some((f, d3v3::STAGES.iter().copied().filter(|s| *s <= res).collect()));
                }
                Control::Continue
            })
            .await?;
            "d3v3.cpp"
        }
    };
    ensure!(refined.is_file(), "{program} finished without writing {}", refined.display());
    check(cancel)?;

    // 3. Back into the model's frame, UVs, the texture from the coarse model.
    on(Progress::new("Painting the refined model", Some(0.92)));
    let out = dir.join("model.glb");
    let (fit, atlas) = cpu(|| -> Result<(artlab_geo::refine::Fit, artlab_geo::refine::Atlas)> {
        let src = Source::load(&coarse_path)?;
        let mut m = PolyMesh::read_obj(&refined)?;
        let fit = artlab_geo::refine::fit_into(&mut m.positions, &src);
        // the coarse model's texture size (4096 for Pixal3D at full detail), docs/model-and-refine.md#unwrapping-large-meshes
        let (low, baked, atlas) = artlab_geo::refine::texture(&m, &src, artlab_geo::refine::texture_size(&src))?;
        let idx: Vec<u32> = low.triangles.iter().flatten().copied().collect();
        let mut glb = Glb::from_textured(TexturedGlb {
            name: "model",
            positions: &low.positions,
            normals: &low.normals,
            tangents: None,
            uvs: &low.uvs,
            indices: &idx,
            base_color: Some(jpeg(image::DynamicImage::ImageRgba8(baked.base_color))?),
            metal_rough: Some(jpeg(image::DynamicImage::ImageRgb8(baked.metal_rough))?),
            normal_map: None,
            metallic: 1.0,
            roughness: 1.0,
        });
        let stored = Glb::read(&coarse_path)?;
        if let Some(extras) = stored.json["asset"].get("extras") {
            glb.json["asset"]["extras"] = extras.clone();
        }
        glb.json["asset"]["extras"]["artlab_refined"] = serde_json::json!(res);
        glb.write(&out)?;
        Ok((fit, atlas))
    })
    .context("painting the refined model")?;
    {
        use std::io::Write;
        let line = format!(
            "[artlab] painted at {s}x{s}: {} charts, xatlas atlas {}x{} after {} pack(s) (first {}x{}), fit residual {:.4} %\n",
            atlas.charts,
            atlas.packed.0,
            atlas.packed.1,
            atlas.packs,
            atlas.first.0,
            atlas.first.1,
            fit.residual * 100.0,
            s = atlas.size,
        );
        std::fs::OpenOptions::new().append(true).create(true).open(&log).and_then(|mut f| f.write_all(line.as_bytes())).ok();
    }
    // The cameras and pictures are the coarse model's: the refined one sits in the same frame.
    if views.is_dir() {
        copy_dir(&views, &out.with_extension("svviews"))?;
    }
    if let Some(note) = Some(coarse_path.with_file_name("views.json")).filter(|p| p.is_file()) {
        std::fs::copy(note, dir.join("views.json"))?;
    }
    std::fs::remove_dir_all(&work).ok();

    let coarse_rel = coarse_path.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| coarse_path.clone());
    let mut settings = rec.as_ref().map(|r| r.settings.clone()).filter(|v| v.is_object()).unwrap_or_else(|| serde_json::json!({}));
    if let Some(o) = settings.as_object_mut() {
        // the coarse model's own markers don't describe this version
        for k in ["hero_from", "fixed_from", "spots", "d3v3", "straightened_from", "straighten"] {
            o.remove(k);
        }
    }
    settings["refined_from"] = serde_json::json!(coarse_rel);
    let picture_rel = picture.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| picture.clone());
    settings["refine"] = serde_json::json!({
        "engine": engine_choice.id(),
        "picture": picture_rel,
        "res": res, "seed": seed % (1 << 32), "faces": done.as_ref().map(|d| d.0), "target_faces": faces, "grids": done.as_ref().map(|d| d.1.clone()),
        "scale": fit.scale, "offset": fit.offset, "fit_residual": fit.residual, "texture": atlas.size,
        "atlas": { "charts": atlas.charts, "packed": [atlas.packed.0, atlas.packed.1], "first": [atlas.first.0, atlas.first.1], "packs": atlas.packs },
    });
    if let Some(n) = &normal {
        settings["refine"]["reference"] = n.settings.clone();
    }
    let mut d3v3_licences = vec!["d3v3", "dinov3-vith16plus", "pixal3d.cpp"];
    if normal.as_ref().is_some_and(|n| n.is_normal()) {
        d3v3_licences.push("qwen-image-2.1");
    }
    let mut prov = match engine_choice {
        RefineEngine::Hi3d => {
            Record::new("model", "artlab Refine detail (hi3d.cpp, Hi3D v1.0)", FileRef::of(&out)?, &["hi3d", "pixal3d.cpp"], settings)
        }
        RefineEngine::D3v3 => Record::new(
            "model",
            "artlab Refine detail (d3v3.cpp, Direct3D-V3 1.1 + DINOv3 ViT-H+/16)",
            FileRef::of(&out)?,
            &d3v3_licences,
            settings,
        ),
    };
    if let Some(old) = &rec {
        prov.inputs = old.inputs.clone();
        prov.models = old.models.clone();
    }
    if let Some(n) = normal {
        prov.models.extend(n.models);
    }
    prov.inputs.push(FileRef::of(&coarse_path)?);
    if !prov.inputs.iter().any(|f| f.path == picture) {
        prov.inputs.push(FileRef::of(&picture)?);
    }
    prov.inherit_licences(&coarse_path);
    prov.seconds = Some(started.elapsed().as_secs_f64());
    prov.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(dir_rel.join("model.glb"))
}
