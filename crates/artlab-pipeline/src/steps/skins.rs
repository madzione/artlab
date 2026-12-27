//! Skins (docs/props-and-painting.md#skins): new paint on a game-ready model whose mesh stays. The edit model redraws
//! the model's own front picture with the change asked for; Pixal3D paints the model's saved
//! shape again from it (the full model comes out with the very same mesh); the new maps are baked
//! onto the game-ready LODs as they are, so the rig made from LOD0 fits every skin.
//!
//! Everything a skin makes lives in `gameready-N/skins/<slug>/`; `variants*.glb` beside the skins
//! hold the original paint and every skin in one file (`KHR_materials_variants`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::gameready::METAL_ROUGH_CAP;
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::catalog::{PIXAL3D_SV, PIXAL3D_VK, Resolved};
use artlab_engines::pixal3d;
use artlab_geo::gameready::{Placement, Source, encode_baked, low_from_glb, rebake};
use artlab_geo::glb::{EmbeddedImage, Glb};
use artlab_geo::pixel_match::Settings as PmSettings;
use artlab_geo::variants::{self, Paint};
use tokio_util::sync::CancellationToken;

use super::{Editor, GameReadyReport, On, check, cpu, fix, input, pixal3d_build, ready, run_sd, scaled, weights_ready, work_dir};
use artlab_core::settings::Cleanup;

pub const SKINS: &str = "skins";
pub const RECORD: &str = "skin.json";
/// The longest change asked for.
pub const MAX_INSTRUCTION: usize = 600;

/// What a skin run does.
#[derive(Debug, Clone)]
pub enum SkinStage {
    /// Redraw the front with the change into [`draft_path`] (to look at before building).
    Draw,
    /// Build the skin from a drawn front.
    Build { picture: PathBuf },
    /// Both, without stopping to look (the CLI).
    DrawAndBuild,
}

#[derive(Debug, Clone)]
pub struct SkinJob {
    /// What to change ("make the armour gold").
    pub instruction: String,
    /// The skin's name in lists and variant menus; None takes it from the instruction.
    pub name: Option<String>,
    pub seed: u64,
    pub stage: SkinStage,
}

/// A finished skin (`skin.json` in its folder).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SkinRecord {
    pub name: String,
    pub instruction: String,
    pub seed: u64,
    pub created: chrono::DateTime<chrono::Local>,
    /// The redrawn front, the repainted full model and the LODs, in the skin's folder.
    pub picture: String,
    pub model: String,
    pub lods: Vec<String>,
    pub seconds: f64,
    /// Share of LOD0's texture painted from the picture.
    #[serde(default)]
    pub trusted: Option<f32>,
}

/// A skin and its folder.
#[derive(Debug, Clone)]
pub struct Skin {
    pub dir: PathBuf,
    pub record: SkinRecord,
}

impl Skin {
    /// LOD0 of the skin, to show.
    pub fn glb(&self) -> PathBuf {
        self.dir.join(self.record.lods.first().map(String::as_str).unwrap_or("model.glb"))
    }
}

/// The skins of the game-ready version `glb` belongs to, oldest first.
pub fn skins_of(glb: &Path) -> Vec<Skin> {
    let Some(dir) = glb.parent().map(|d| d.join(SKINS)) else { return vec![] };
    let Ok(entries) = std::fs::read_dir(&dir) else { return vec![] };
    let mut out: Vec<Skin> = entries
        .flatten()
        .filter_map(|e| {
            let text = std::fs::read_to_string(e.path().join(RECORD)).ok()?;
            Some(Skin { dir: e.path(), record: serde_json::from_str(&text).ok()? })
        })
        .collect();
    out.sort_by_key(|s| s.record.created);
    out
}

/// Where Draw puts its picture for this seed (in the asset's work folder).
pub fn draft_path(lib: &Library, asset: &Asset, seed: u64) -> PathBuf {
    lib.dir(&asset.id).join(".work").join(format!("skin-draft-{seed}.png"))
}

/// What the edit model is asked. The keep-list matters more than the change: Pixal3D paints the
/// picture straight onto the old shape, so a moved arm or a re-framed picture paints onto thin air,
/// and a part the edit invents gets painted on regardless.
pub fn skin_prompt(instruction: &str) -> String {
    format!(
        "{}. This is the only change. Pose, face, proportions, every part and its shape, the place and size in the frame, the \
         plain background and the lighting stay exactly as they are in the picture. No part is added and none is taken away.",
        instruction.trim().trim_end_matches('.')
    )
}

/// The skin's name: the one given, or the change without its "make the" ("Make the boots white" → "Boots white").
pub fn skin_name(instruction: &str, name: Option<&str>) -> String {
    let given = name.map(|n| n.split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default();
    if !given.is_empty() {
        return given.chars().take(60).collect();
    }
    let mut words: Vec<&str> = instruction.split_whitespace().collect();
    let lower = |w: &str| w.to_lowercase();
    if words.first().is_some_and(|w| lower(w) == "please") {
        words.remove(0);
    }
    if words.first().is_some_and(|w| ["make", "change", "turn", "paint", "give"].contains(&lower(w).as_str())) {
        words.remove(0);
        if words.first().is_some_and(|w| ["the", "her", "his", "its", "their"].contains(&lower(w).as_str())) {
            words.remove(0);
        }
    }
    let text = if words.is_empty() { instruction.trim().to_string() } else { words.join(" ") };
    let text = text.trim_end_matches('.');
    let mut c = text.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).take(60).collect(),
        None => "Skin".into(),
    }
}

/// The game-ready model a skin is made for, its full model and that model's saved shape; or why
/// there can't be skins.
pub struct SkinBase {
    pub gameready: PathBuf,
    pub report: GameReadyReport,
    pub model: PathBuf,
    pub shape: PathBuf,
    /// The model's front picture as Pixal3D saw it, and its camera folder.
    pub front: PathBuf,
    pub views: PathBuf,
}

pub fn skin_base(lib: &Library, asset: &Asset) -> Result<SkinBase> {
    ensure!(asset.want != Want::Props, "Prop sheets have no skins yet.");
    let gameready = input(lib, asset, Step::GameReady).context("Skins start from a game-ready model. Make it game-ready first.")?;
    let report = GameReadyReport::beside(&gameready).context("This game-ready version has no report.json")?;
    let model = Record::inputs_of(&gameready)
        .into_iter()
        .find(|p| p.file_name().is_some_and(|n| n == "model.glb"))
        .context("This game-ready version doesn't say which 3D model it was made from")?;
    ensure!(model.is_file(), "The 3D model this game-ready version was made from is gone ({})", model.display());
    if fix::fixed_from(&model).is_some() {
        bail!(
            "This game-ready model was made from a 3D model fixed by hand. A skin paints the shape Pixal3D made, which \
             would bring the fixed spots back: make skins from a game-ready version of an unfixed 3D model."
        );
    }
    if super::refine::refined_from(&model).is_some() {
        bail!(
            "This game-ready model was made from a refined model, which has no saved Pixal3D shape. Make skins from a game-ready version of the model before refining."
        );
    }
    if super::texture::textured_from(&model).is_some() {
        bail!(
            "This game-ready model was made from a model painted with UltraTex, which has no saved Pixal3D shape. Make skins from a game-ready version of the model before it was painted."
        );
    }
    if super::d3v3_model::built_by_d3v3(&model) {
        bail!(
            "This game-ready model was made from a VecShape model, which has no Pixal3D shape to paint again. Skins need a model Pixal3D built."
        );
    }
    if super::hero::hero_from(&model).is_some() {
        bail!(
            "This game-ready model was made from a hero-face model, which has no saved shape. Make skins from a game-ready version of the body before the hero face."
        );
    }
    if super::straighten::straightened_from(&model).is_some() {
        bail!(
            "This game-ready model was made from a straightened model, which has no saved Pixal3D shape. Make skins from a game-ready version of the model before straightening."
        );
    }
    let shape = pixal3d::shape_file(&model);
    ensure!(
        shape.is_file(),
        "This 3D model was made before skins, so it kept no shape to paint again. Make the 3D model again (and then \
         game-ready) to give it skins."
    );
    let views = model.with_extension("svviews");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(views.join("transforms.json")).context("the model's cameras")?)?;
    let file = meta["frames"][0]["file_path"].as_str().context("the model's cameras list no front")?;
    let front = views.join(file);
    ensure!(front.is_file(), "The model's front picture is missing ({})", front.display());
    Ok(SkinBase { gameready, report, model, shape, front, views })
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    job: &SkinJob,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<()> {
    let instruction = job.instruction.trim();
    ensure!(!instruction.is_empty(), "Say what to change, for example \"make the armour gold\".");
    ensure!(instruction.chars().count() <= MAX_INSTRUCTION, "Keep the change under {MAX_INSTRUCTION} characters.");
    let base = skin_base(lib, asset)?;
    match &job.stage {
        SkinStage::Draw => draw(r, lib, asset, s, &base, instruction, job.seed, on, cancel).await.map(|_| ()),
        SkinStage::Build { picture } => build(r, lib, asset, s, &base, job, picture, on, cancel).await,
        SkinStage::DrawAndBuild => {
            let picture = draw(r, lib, asset, s, &base, instruction, job.seed, &mut scaled(on, 0.0, 0.3), cancel).await?;
            build(r, lib, asset, s, &base, job, &picture, &mut scaled(on, 0.3, 1.0), cancel).await
        }
    }
}

/// Redraw the model's staged front with the change; the drawing gets the front's own outline back,
/// so Pixal3D frames it exactly as it framed the model.
#[allow(clippy::too_many_arguments)]
async fn draw(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    base: &SkinBase,
    instruction: &str,
    seed: u64,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let ed = Editor::new(r, s)?;
    let work = work_dir(lib, asset)?;
    let front = artlab_geo::picture::open(&base.front).with_context(|| format!("reading {}", base.front.display()))?.to_rgba8();
    let reference = work.join("skin-reference.png");
    artlab_geo::brush::on_grey(&front, artlab_geo::brush::BACKDROP_GREY).save(&reference)?;
    let drawn = work.join(format!("skin-drawn-{seed}.png"));
    let req = ed.request(skin_prompt(instruction), reference, seed, drawn.clone(), front.width(), front.height());
    {
        let mut named = |mut p: Progress| {
            p.phase = format!("Drawing the skin: {}", p.phase.to_lowercase());
            on(p)
        };
        run_sd(r, &req, &work.join("skin.log"), &mut named, cancel).await?;
    }
    let mut out = artlab_geo::picture::open(&drawn)?.to_rgba8();
    if out.dimensions() != front.dimensions() {
        out = image::imageops::resize(&out, front.width(), front.height(), image::imageops::FilterType::Lanczos3);
    }
    for (o, f) in out.pixels_mut().zip(front.pixels()) {
        o.0[3] = f.0[3];
    }
    let path = draft_path(lib, asset, seed);
    out.save(&path)?;
    if let Ok(fref) = FileRef::of(&path) {
        let mut rec =
            Record::new("skin-draft", "stable-diffusion.cpp sd-cli", fref, &[ed.component(), "stable-diffusion.cpp"], ed.settings());
        rec.models = ed.models();
        rec.write().ok();
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(path)
}

/// A folder name for the skin, unused so far.
fn skin_dir(gameready: &Path, name: &str) -> PathBuf {
    let root = gameready.parent().unwrap_or(Path::new(".")).join(SKINS);
    let slug = artlab_core::library::slug(name, 32);
    let mut dir = root.join(&slug);
    let mut n = 2;
    while dir.exists() {
        dir = root.join(format!("{slug}-{n}"));
        n += 1;
    }
    dir
}

fn embedded(bytes: &[u8], mime: &'static str) -> EmbeddedImage {
    EmbeddedImage { bytes: bytes.to_vec(), mime }
}

#[allow(clippy::too_many_arguments)]
async fn build(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    base: &SkinBase,
    job: &SkinJob,
    picture: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<()> {
    ready(&r.trellis_cli, PIXAL3D_VK.label)?;
    ready(&r.post_replay, PIXAL3D_VK.label)?;
    weights_ready(&PIXAL3D_SV, &r.models_dir)?;
    ensure!(picture.is_file(), "The skin's picture is gone ({}). Draw it again.", picture.display());
    let started = std::time::Instant::now();
    let name = skin_name(&job.instruction, job.name.as_deref());
    let dir = skin_dir(&base.gameready, &name);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let _work_guard = super::WorkDirGuard(work.clone());
    let log = dir.join("log.txt");

    // The views folder: the build's front camera only, and the new front in place of the old.
    let views = dir.join("views");
    std::fs::create_dir_all(&views)?;
    let mut meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(base.views.join("transforms.json"))?)?;
    let front = meta["frames"][0].clone();
    meta["frames"] = serde_json::json!([front]);
    std::fs::write(views.join("transforms.json"), serde_json::to_string_pretty(&meta)?)?;
    let file = front["file_path"].as_str().context("front without a file")?;
    std::fs::copy(picture, views.join(file))?;
    std::fs::copy(picture, dir.join("front.png"))?;

    // Pixal3D paints the saved shape from it.
    let rec = Record::read(&base.model);
    let num = |k: &str| rec.as_ref().and_then(|r| r.settings.get(k)).and_then(|v| v.as_f64());
    let req = pixal3d::ModelRequest {
        cutout: picture.to_path_buf(),
        seed: num("seed").map(|v| v as u64).unwrap_or(asset.seed),
        gss: num("gss").map(|v| v as f32).unwrap_or(s.model.gss),
        no_fa: s.model.no_fa,
        res: num("res").map(|v| v as u32).unwrap_or(1024).max(1024),
        dump: work.join("skin.post.bin"),
        glb: work.join("model.glb"),
    };
    let model = dir.join("model.glb");
    {
        let mut part = scaled(on, 0.0, 0.6);
        let mut named = |mut p: Progress| {
            p.phase = format!("Painting the skin: {}", p.phase.to_lowercase());
            part(p)
        };
        pixal3d_build(
            r,
            &pixal3d::repaint_command(r, &views, &base.shape, &req),
            &req,
            pixal3d::FULL_FACES,
            2048,
            Cleanup::Pixal3d,
            &log,
            &mut named,
            cancel,
        )
        .await?;
    }
    std::fs::rename(&req.glb, &model)?;
    check(cancel)?;

    // New maps on the game-ready LODs as they are.
    on(Progress::new("Baking the skin onto the game-ready model", Some(0.62)));
    let gr_dir = base.gameready.parent().context("game-ready folder")?.to_path_buf();
    let report = base.report.clone();
    let (lods, trusted) = cpu(|| -> Result<(Vec<String>, Option<f32>)> {
        let src = Source::load(&model)?;
        let place = Placement::standing(src.bounds, report.height_m);
        let views = artlab_geo::pixel_match::load_views(&views).ok();
        let mut files = Vec::new();
        let mut trusted = None;
        for (k, lod) in report.lods.iter().enumerate() {
            let glb = Glb::read(&gr_dir.join(&lod.file))?;
            let low = low_from_glb(&glb, place)?;
            let (baked, painted) =
                rebake(&low, &src, lod.texture, views.as_ref().map(|(v, sc)| (v.as_slice(), *sc)), &PmSettings::default());
            if k == 0 {
                trusted = painted.as_ref().map(|p| p.trust.iter().filter(|&&t| t >= 0.9).count() as f32 / p.trust.len().max(1) as f32);
            }
            let stored = glb.material_images()?;
            let maps = encode_baked(&baked, stored.normal.is_some(), stored.metal_rough.is_some(), METAL_ROUGH_CAP)?;
            let paint = Paint {
                base: embedded(&maps.base_color, "image/jpeg"),
                metal_rough: maps.metal_rough.as_deref().map(|b| embedded(b, "image/jpeg")),
                normal: maps.normal.as_deref().map(|b| embedded(b, "image/png")),
            };
            variants::repaint(&glb, &paint)?.write(&dir.join(&lod.file))?;
            if k == 0 {
                let stem = Path::new(&lod.file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                std::fs::write(dir.join(format!("{stem}-base.jpg")), &maps.base_color)?;
            }
            files.push(lod.file.clone());
        }
        Ok((files, trusted))
    })?;
    std::fs::remove_dir_all(&work).ok();

    let record = SkinRecord {
        name: name.clone(),
        instruction: job.instruction.trim().to_string(),
        seed: job.seed,
        created: chrono::Local::now(),
        picture: "front.png".into(),
        model: "model.glb".into(),
        lods,
        seconds: started.elapsed().as_secs_f64(),
        trusted,
    };
    std::fs::write(dir.join(RECORD), serde_json::to_string_pretty(&record)?)?;
    let mut prov = Record::new(
        "skin",
        "pixal3d.cpp trellis-cli (saved shape repainted) + artlab bake",
        FileRef::of(&model)?,
        &["pixal3d-sv", "dinov3", "pixal3d.cpp"],
        serde_json::to_value(&record)?,
    );
    prov.inputs.push(FileRef::of(&base.model)?);
    prov.inputs.push(FileRef::of(&dir.join("front.png"))?);
    prov.inherit_licences(&base.model);
    prov.inherit_licences(&base.gameready);
    if Record::read(picture).is_some() {
        prov.inherit_licences(picture);
    } else if let Ok(ed) = Editor::new(r, s) {
        prov.add_licence(ed.component());
        prov.add_licence("stable-diffusion.cpp");
    }
    prov.write()?;

    on(Progress::new("Writing the variants files", Some(0.97)));
    write_variants(lib, asset, &base.gameready)?;
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

/// The paint of a skin's LOD0 (its pictures as stored).
fn paint_of(glb: &Path) -> Result<Paint> {
    let m = Glb::read(glb)?.material_images()?;
    Ok(Paint { base: m.base_color.context("a skin without a colour map")?, metal_rough: m.metal_rough, normal: m.normal })
}

/// `variants.glb` (LOD0), and `variants-rigged.glb` / `variants-moves.glb` when the current rig and
/// moves were made from this game-ready version: the original paint and every skin in one file.
pub fn write_variants(lib: &Library, asset: &Asset, gameready: &Path) -> Result<Vec<PathBuf>> {
    let skins = skins_of(gameready);
    let root = gameready.parent().context("game-ready folder")?.join(SKINS);
    let mut written = Vec::new();
    if skins.is_empty() {
        return Ok(written);
    }
    let paints: Vec<(String, Paint)> = skins.iter().map(|s| Ok((s.record.name.clone(), paint_of(&s.glb())?))).collect::<Result<_>>()?;
    let mut targets = vec![(gameready.to_path_buf(), "variants.glb")];
    // Recorded inputs are absolute; compare their tail inside the asset folder (a copied library keeps it).
    let rel = |p: &Path| p.strip_prefix(lib.dir(&asset.id)).map(Path::to_path_buf).unwrap_or_else(|_| p.to_path_buf());
    let made_from = |file: &Path, input: &Path| Record::inputs_of(file).iter().any(|i| i.ends_with(rel(input)));
    let current = |step: Step| asset.current(step).map(|r| lib.abs(asset, r)).filter(|p| p.is_file());
    if let Some(rig) = current(Step::Rig).filter(|r| made_from(r, gameready)) {
        if let Some(moves) = current(Step::Animate).filter(|m| made_from(m, &rig)) {
            targets.push((moves, "variants-moves.glb"));
        }
        targets.push((rig, "variants-rigged.glb"));
    }
    for (file, name) in targets {
        let glb = Glb::read(&file)?;
        let out = root.join(name);
        variants::with_variants(&glb, "Original", &paints)?.write(&out)?;
        written.push(out);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_prompts() {
        assert_eq!(skin_name("Make the boots white.", None), "Boots white");
        assert_eq!(skin_name("please paint his armour gold", None), "Armour gold");
        assert_eq!(skin_name("a red cape", None), "A red cape");
        assert_eq!(skin_name("make the x", Some("  Winter   coat ")), "Winter coat");
        let p = skin_prompt("make the cape red.");
        assert!(p.starts_with("make the cape red. This is the only change."));
    }
}
