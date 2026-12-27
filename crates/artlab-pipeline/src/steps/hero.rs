//! Hero face (docs/props-and-painting.md#hero-face): the current 3D model's head built again from an upscaled crop of its
//! picture and grafted on, as a new version of the Model step.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::catalog::{PIXAL3D_SV, PIXAL3D_VK, REALESRGAN, Resolved, SD_VULKAN};
use artlab_engines::pixal3d;
use artlab_engines::process::Control;
use artlab_engines::sd;
use artlab_geo::glb::{EmbeddedImage, Glb, TexturedGlb};
use artlab_geo::hero;
use artlab_geo::pixel_match::{View, load_views, to_view_space};
use glam::DMat4;
use image::RgbaImage;
use tokio_util::sync::CancellationToken;

use super::{On, check, cpu, engine, input, pixal3d_build, ready, scaled, weights_ready};
use crate::RunOptions;
use artlab_core::settings::Cleanup;

/// Whether `model` is a hero model (made by this step), and from which version.
pub fn hero_from(model: &Path) -> Option<String> {
    Record::read(model)?.settings.get("hero_from")?.as_str().map(String::from)
}

fn jpeg(img: &RgbaImage) -> Result<EmbeddedImage> {
    let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&rgb)?;
    Ok(EmbeddedImage { bytes: out.into_inner(), mime: "image/jpeg" })
}

/// One frame of a `transforms.json`.
fn frame(file: &str, view: &View, cam_to_world: DMat4) -> serde_json::Value {
    let rows = cam_to_world.transpose().to_cols_array_2d();
    serde_json::json!({ "file_path": file, "camera_angle_x": view.fov_x, "transform_matrix": rows })
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    ensure!(asset.want == Want::Character, "Hero face is for characters.");
    ready(&r.trellis_cli, PIXAL3D_VK.label)?;
    ready(&r.post_replay, PIXAL3D_VK.label)?;
    ready(&r.sd_cli, SD_VULKAN.label)?;
    weights_ready(&PIXAL3D_SV, &r.models_dir)?;
    weights_ready(&REALESRGAN, &r.models_dir)?;
    let body_path = input(lib, asset, Step::Model)?;
    if hero_from(&body_path).is_some() {
        bail!("This 3D model already has a hero face. Pick the version before it to make another.");
    }
    let started = std::time::Instant::now();
    let dir_rel = lib.next_version_path(asset, Step::Model, "");
    let dir = lib.abs(asset, &dir_rel);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let _work_guard = super::WorkDirGuard(work.clone());
    let log = dir.join("log.txt");

    // 1. Where the head is, and its crop from the model's front picture.
    on(Progress::new("Finding the head", Some(0.0)));
    let (body, views, body_scale) = cpu(|| -> Result<_> {
        let body = Glb::read(&body_path)?.textured_mesh()?;
        let (views, scale) = load_views(&body_path.with_extension("svviews")).context("the model's pictures (model.svviews)")?;
        Ok((body, views, scale))
    })?;
    let cut = hero::neck_cut(&body.positions)
        .context("Couldn't find the neck on this model (its outline doesn't narrow under the head: a hood, long hair or a collar).")?;
    let front = views.first().context("the model has no views")?;
    let b = hero::head_box(&body.positions, cut.neck, front, body_scale).context("The head isn't in the model's front picture")?;
    let (x0, y0, side) = hero::crop_square(b, front.image.width(), front.image.height());
    let crop = image::imageops::crop_imm(&front.image, x0, y0, side, side).to_image();
    let grey = work.join("head-crop.png");
    artlab_geo::brush::on_grey(&crop, artlab_geo::brush::BACKDROP_GREY).save(&grey)?;

    // 2. Enlarged 4× (Real-ESRGAN), the crop's own outline enlarged alongside.
    on(Progress::new("Enlarging the face", Some(0.03)));
    let up = work.join("head-up.png");
    let model = REALESRGAN.file(&r.models_dir, REALESRGAN.files[0].name);
    engine(&sd::upscale_command(r, &model, &grey, &up), &log, cancel, "The upscaler", |_| Control::Continue).await?;
    ensure!(up.is_file(), "The upscaler finished without writing {}", up.display());
    let head_pic = work.join("head.png");
    {
        let mut rgba = artlab_geo::picture::open(&up)?.to_rgba8();
        let alpha = image::imageops::resize(&crop, rgba.width(), rgba.height(), image::imageops::FilterType::Lanczos3);
        for (p, a) in rgba.pixels_mut().zip(alpha.pixels()) {
            p.0[3] = a.0[3];
        }
        rgba.save(&head_pic)?;
    }
    check(cancel)?;

    // 3. The head built on its own: it fills Pixal3D's whole box now.
    let rec = Record::read(&body_path);
    let num = |k: &str| rec.as_ref().and_then(|r| r.settings.get(k)).and_then(|v| v.as_f64());
    // Standard detail by default: the head fills the whole box, so 1024 already gives it far more cells than the
    // body's build did; 1536 measured 40k tokens and ~30 min on the knight's head.
    let res = artlab_core::settings::ModelRes::check(opts.res.unwrap_or(1024)).map_err(|e| anyhow::anyhow!(e))?;
    let req = pixal3d::ModelRequest {
        cutout: head_pic.clone(),
        seed: opts.seed.or(num("seed").map(|v| v as u64)).unwrap_or(asset.seed),
        gss: s.model.gss,
        no_fa: s.model.no_fa,
        res,
        dump: work.join("head.post.bin"),
        glb: work.join("head.glb"),
    };
    {
        let mut part = scaled(on, 0.05, 0.9);
        let mut named = |mut p: Progress| {
            p.phase = format!("Building the head: {}", p.phase.to_lowercase());
            part(p)
        };
        pixal3d_build(r, &pixal3d::model_command(r, &req), &req, pixal3d::FULL_FACES, 2048, Cleanup::Pixal3d, &log, &mut named, cancel)
            .await?;
    }
    check(cancel)?;

    // 4. The graft, and the pictures Pixel Match will paint it from.
    on(Progress::new("Putting the head on", Some(0.92)));
    let out = dir.join("model.glb");
    let head_views_dir = req.glb.with_extension("svviews");
    let (graft, fit, repaint, stitched) = cpu(|| -> Result<(hero::Graft, hero::HeadFit, Option<hero::Repaint>, bool)> {
        let mut head = Glb::read(&req.glb)?.textured_mesh()?;
        let (hlo, hhi) = head.positions.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
        // The crop shows some neck and shoulder; where the head model's own neck isn't clear, its lower quarter is that.
        let head_neck = hero::neck_cut(&head.positions).map(|c| c.neck).unwrap_or(hlo + 0.25 * (hhi - hlo));
        let placed = hero::place_on(&body.positions, cut.neck, &head.positions, head_neck).context("couldn't place the head")?;
        // Fitted onto the old head's surface (turn, scale, offset; refused when it would move it much).
        let fit = hero::fit_to_old_head(&body, cut, &head.positions, placed).unwrap_or(hero::HeadFit {
            graft: placed,
            before: f32::NAN,
            after: f32::NAN,
            rounds: 0,
            taken: false,
        });
        let g = fit.graft;
        // What the head's picture never showed (the back, the sides) painted from the old head, which the body's build
        // painted from all its views.
        let (hviews, hscale) = load_views(&head_views_dir)?;
        let hv = hviews.first().context("the head model has no views")?;
        let mut seen_by = hv.clone();
        seen_by.cam_to_world = g.camera(hv.cam_to_world, hscale, body_scale);
        let mut moved = head.clone();
        moved.positions = head.positions.iter().map(|&p| g.apply(p)).collect();
        moved.normals = head.normals.iter().map(|&n| g.turn(n)).collect();
        let repaint = match hero::repaint_unseen(&mut moved, &seen_by, &body, cut, body_scale) {
            Ok(r) => {
                head.base_color = moved.base_color;
                Some(r)
            }
            Err(e) => {
                tracing::warn!("hero face: the head's back and sides keep their own paint: {e:#}");
                None
            }
        };
        let grafted = hero::graft(&body, cut, &head, g)?;
        let joined = grafted.mesh;
        let stored = Glb::read(&body_path)?;
        let idx: Vec<u32> = joined.triangles.iter().flatten().copied().collect();
        let mut glb = Glb::from_textured(TexturedGlb {
            name: "model",
            positions: &joined.positions,
            normals: &joined.normals,
            tangents: None,
            uvs: &joined.uvs,
            indices: &idx,
            base_color: joined.base_color.as_ref().map(jpeg).transpose()?,
            metal_rough: joined.metal_rough.as_ref().map(jpeg).transpose()?,
            normal_map: None,
            metallic: 1.0,
            roughness: 1.0,
        });
        if let Some(extras) = stored.json["asset"].get("extras") {
            glb.json["asset"]["extras"] = extras.clone();
        }
        glb.json["asset"]["extras"]["artlab_hero"] = serde_json::json!(true);
        glb.write(&out)?;

        // The body's pictures with the head blanked, plus the head's own picture, its camera moved with it.
        let vdir = out.with_extension("svviews");
        std::fs::create_dir_all(&vdir)?;
        let mut frames = Vec::new();
        let neck_ring: Vec<_> = body.positions.iter().filter(|p| (p[1] - cut.neck).abs() < 0.01 * (cut.top - cut.neck)).copied().collect();
        for (i, v) in views.iter().enumerate() {
            let mut img = v.image.clone();
            if let Some(hb) = hero::head_box(&body.positions, cut.neck, v, body_scale) {
                let w2c = v.cam_to_world.inverse();
                let rows: Vec<f64> =
                    neck_ring.iter().map(|p| v.project_cam(w2c.transform_point3(to_view_space(*p, body_scale))).1).collect();
                let neck_row = if rows.is_empty() { hb[3] } else { rows.iter().sum::<f64>() / rows.len() as f64 };
                hero::mask_head(&mut img, hb, neck_row);
            }
            let file = format!("body_{i:03}.png");
            img.save(vdir.join(&file))?;
            frames.push(frame(&file, v, v.cam_to_world));
        }
        hv.image.save(vdir.join("head.png"))?;
        frames.push(frame("head.png", hv, g.camera(hv.cam_to_world, hscale, body_scale)));
        let meta = serde_json::json!({ "camera_angle_x": front.fov_x, "mesh_scale": body_scale, "frames": frames });
        std::fs::write(vdir.join("transforms.json"), serde_json::to_string_pretty(&meta)?)?;
        Ok((g, fit, repaint, grafted.stitched))
    })?;
    if let Some(note) = Some(body_path.with_file_name("views.json")).filter(|p| p.is_file()) {
        std::fs::copy(note, dir.join("views.json"))?;
    }
    std::fs::copy(&head_pic, dir.join("head.png"))?;
    std::fs::remove_dir_all(&work).ok();

    let body_rel = body_path.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| body_path.clone());
    let mut settings = rec.as_ref().map(|r| r.settings.clone()).filter(|v| v.is_object()).unwrap_or_else(|| serde_json::json!({}));
    settings["hero_from"] = serde_json::json!(body_rel);
    settings["hero"] = serde_json::json!({
        "neck": cut.neck, "crop": [x0, y0, side], "head_res": res, "head_seed": req.seed,
        "scale": graft.scale, "offset": graft.offset, "rotation": graft.rotation, "upscaler": REALESRGAN.files[0].name,
        "fit": { "taken": fit.taken, "gap_before": fit.before, "gap_after": fit.after, "rounds": fit.rounds, "degrees": graft.degrees() },
        "repaint": repaint, "stitched": stitched,
    });
    let mut prov = Record::new(
        "model",
        "artlab Hero face (Real-ESRGAN, pixal3d.cpp, graft)",
        FileRef::of(&out)?,
        &["real-esrgan", "stable-diffusion.cpp"],
        settings,
    );
    if let Some(old) = &rec {
        prov.inputs = old.inputs.clone();
        prov.models = old.models.clone();
        prov.engine_version = old.engine_version.clone();
    }
    prov.inputs.push(FileRef::of(&body_path)?);
    prov.inherit_licences(&body_path);
    prov.seconds = Some(started.elapsed().as_secs_f64());
    prov.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(dir_rel.join("model.glb"))
}
