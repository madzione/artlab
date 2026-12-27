//! Fix a spot (docs/props-and-painting.md#fix-a-spot): marked spots are applied to the full-detail 3D model as a preview
//! (CPU only, seconds, so it doesn't wait behind GPU work); keeping the preview makes a new
//! version of the Model step, which Game-ready, the Props split and the rig then build from.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library, StepState};
use artlab_geo::spot_fix::{self, FixReport, MAX_SPOTS, Mode, Spot};

use super::input;

/// Where previews live inside an asset's folder (not a version; cleared by Keep and Discard).
const PREVIEWS: &str = ".work";
const PREVIEW_PREFIX: &str = "fix-preview-";

#[derive(Debug, Clone)]
pub struct FixPreview {
    /// The patched model, to show and to keep.
    pub file: PathBuf,
    pub report: FixReport,
}

/// Whether `path` is a preview this module wrote for `asset`.
fn is_preview(lib: &Library, asset: &Asset, path: &Path) -> bool {
    path.parent() == Some(lib.dir(&asset.id).join(PREVIEWS).as_path())
        && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(PREVIEW_PREFIX) && n.ends_with(".glb"))
}

/// The pictures and cameras the model was built from (`model.svviews/`), when it has them.
fn views_of(model: &Path) -> Result<Option<(Vec<artlab_geo::pixel_match::View>, f64)>> {
    let dir = model.with_extension("svviews");
    if !dir.join("transforms.json").is_file() {
        return Ok(None);
    }
    Ok(Some(artlab_geo::pixel_match::load_views(&dir).with_context(|| format!("reading the pictures in {}", dir.display()))?))
}

/// Apply `spots` to the asset's current 3D model, or to `base` (the preview before, when patching
/// again), and write a new preview. The preview before is removed: it is superseded.
pub fn fix_preview(lib: &Library, asset: &Asset, base: Option<&Path>, spots: &[Spot]) -> Result<FixPreview> {
    ensure!((1..=MAX_SPOTS).contains(&spots.len()), "Mark between 1 and {MAX_SPOTS} spots, then Patch.");
    let spots: Vec<Spot> = spots.iter().map(|s| s.checked()).collect::<Result<_, _>>().map_err(anyhow::Error::msg)?;
    let model = input(lib, asset, Step::Model)?;
    let base = match base {
        Some(b) => {
            ensure!(is_preview(lib, asset, b) && b.is_file(), "That preview is gone. Patch again from the model.");
            b.to_path_buf()
        }
        None => model.clone(),
    };
    let views = views_of(&model)?;
    if views.is_none() && spots.iter().any(|s| s.mode == Mode::Repaint) {
        bail!("Repaint needs the pictures this model was built from, and this one has none (make the 3D model again).");
    }
    let dir = lib.dir(&asset.id).join(PREVIEWS);
    std::fs::create_dir_all(&dir)?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let mut n = 0;
    let out = loop {
        let candidate = dir.join(format!("{PREVIEW_PREFIX}{stamp}-{n}.glb"));
        if !candidate.exists() && candidate != base {
            break candidate;
        }
        n += 1;
    };
    let report = spot_fix::fix_file(&base, &out, &spots, views.as_ref().map(|(v, s)| (v.as_slice(), *s)))?;
    if !report.changed() {
        std::fs::remove_file(&out).ok();
        bail!("Nothing changed: mark spots right on the model.");
    }
    if base != model {
        std::fs::remove_file(&base).ok();
    }
    Ok(FixPreview { file: out, report })
}

/// Drop a preview.
pub fn fix_discard(lib: &Library, asset: &Asset, preview: &Path) {
    if is_preview(lib, asset, preview) {
        std::fs::remove_file(preview).ok();
    }
}

/// Keep a preview as the next version of the asset's Model step (`model-N/model.glb`), with
/// the source model's pictures and cameras and its record's settings, plus where it was fixed
/// from and every spot of the session. Returns the new file, relative to the asset folder.
pub fn fix_keep(lib: &Library, asset_id: &str, preview: &Path, spots: &[Spot], reports: &[FixReport]) -> Result<PathBuf> {
    let mut asset = lib.load(asset_id)?;
    ensure!(is_preview(lib, &asset, preview) && preview.is_file(), "That preview is gone. Patch again from the model.");
    let source_rel = asset.current(Step::Model).context("This asset has no 3D model")?.to_path_buf();
    let source = lib.abs(&asset, &source_rel);
    let dir_rel = lib.next_version_path(&asset, Step::Model, "");
    let dir = lib.abs(&asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let out = dir.join("model.glb");
    std::fs::rename(preview, &out).or_else(|_| std::fs::copy(preview, &out).map(|_| ()))?;
    std::fs::remove_file(preview).ok();
    // Pixel Match's pictures and the Model card's note on where the views came from.
    let views = source.with_extension("svviews");
    if views.is_dir() {
        copy_dir(&views, &out.with_extension("svviews"))?;
    }
    let note = source.with_file_name("views.json");
    if note.is_file() {
        std::fs::copy(&note, dir.join("views.json"))?;
    }
    let old = Record::read(&source);
    let mut settings = old.as_ref().map(|r| r.settings.clone()).unwrap_or_else(|| serde_json::json!({}));
    if !settings.is_object() {
        settings = serde_json::json!({});
    }
    settings["fixed_from"] = serde_json::json!(source_rel);
    settings["spots"] = serde_json::to_value(spots)?;
    settings["fix"] = serde_json::to_value(reports)?;
    let mut rec = Record::new("model", "artlab Fix a spot", FileRef::of(&out)?, &[], settings);
    if let Some(old) = &old {
        // What the source was built from stays its input (so it is still flagged when a newer
        // picture comes), and the source itself is one more.
        rec.inputs = old.inputs.clone();
        rec.models = old.models.clone();
        rec.engine_version = old.engine_version.clone();
    }
    rec.inputs.push(FileRef::of(&source)?);
    rec.inherit_licences(&source);
    rec.write()?;
    let rel = dir_rel.join("model.glb");
    lib.set_step(&mut asset, Step::Model, StepState::Done, Some(rel.clone()), None)?;
    Ok(rel)
}

/// Whether the model was made by Fix a spot (it has no engine data of its own).
pub fn fixed_from(model: &Path) -> Option<String> {
    Record::read(model)?.settings.get("fixed_from")?.as_str().map(String::from)
}

pub(super) fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_dir(&e.path(), &target)?;
        } else {
            std::fs::copy(e.path(), target)?;
        }
    }
    Ok(())
}

/// Remove previews left behind (the studio closed during a session); one session runs at a time.
pub fn fix_clear_previews(lib: &Library, asset_id: &str) {
    let Ok(entries) = std::fs::read_dir(lib.dir(asset_id).join(PREVIEWS)) else { return };
    for e in entries.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(PREVIEW_PREFIX) && name.ends_with(".glb") {
            std::fs::remove_file(e.path()).ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::plan::{Have, Want};
    use artlab_geo::glb::{EmbeddedImage, Glb, TexturedGlb};

    /// A 21 × 21 grid one unit across, its middle vertex sunk (a pocket), saved as a model version.
    fn asset_with_model(lib: &Library) -> Asset {
        let n = 21;
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (j as f32 / (n - 1) as f32, i as f32 / (n - 1) as f32);
                positions.push([x, y, if (i, j) == (10, 10) { -0.3 } else { 0.0 }]);
                uvs.push([x * 0.5, y * 0.5]);
            }
        }
        let mut indices = Vec::new();
        for i in 0..n - 1 {
            for j in 0..n - 1 {
                let (a, b, c, d) = (i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1);
                indices.extend([a as u32, b as u32, d as u32, a as u32, d as u32, c as u32]);
            }
        }
        let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(64, 64, image::Rgb([200, 100, 50])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let glb = Glb::from_textured(TexturedGlb {
            name: "model",
            positions: &positions,
            normals: &normals,
            tangents: None,
            uvs: &uvs,
            indices: &indices,
            base_color: Some(EmbeddedImage { bytes: png.into_inner(), mime: "image/png" }),
            metal_rough: None,
            normal_map: None,
            metallic: 0.0,
            roughness: 1.0,
        });
        let mut asset = lib.create(Have::Idea, Want::Prop, "grid", "grid", 1, vec![]).unwrap();
        let rel = PathBuf::from("model-1/model.glb");
        std::fs::create_dir_all(lib.abs(&asset, Path::new("model-1"))).unwrap();
        glb.write(&lib.abs(&asset, &rel)).unwrap();
        lib.set_step(&mut asset, Step::Model, StepState::Done, Some(rel), None).unwrap();
        asset
    }

    #[test]
    fn preview_then_keep_makes_a_new_model_version() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let asset = asset_with_model(&lib);
        let pocket = Spot { point: [0.5, 0.5, -0.1], size: 0.08, mode: Mode::Fill, strength: 0.6 };
        // Repaint needs pictures this model doesn't have.
        let repaint = Spot { mode: Mode::Repaint, ..pocket };
        assert!(fix_preview(&lib, &asset, None, &[repaint]).is_err());
        // A spot off the model changes nothing.
        let off = Spot { point: [5.0, 5.0, 5.0], ..pocket };
        assert!(fix_preview(&lib, &asset, None, &[off]).is_err());

        let first = fix_preview(&lib, &asset, None, &[pocket]).unwrap();
        assert!(first.report.spots[0].cut > 0 && first.report.spots[0].capped == 1, "{:?}", first.report);
        // Patching again builds on the preview, which it supersedes.
        let smooth = Spot { point: [0.3, 0.3, 0.0], mode: Mode::Smooth, ..pocket };
        let second = fix_preview(&lib, &asset, Some(&first.file), &[smooth]).unwrap();
        assert!(!first.file.exists() && second.file.exists());

        let rel = fix_keep(&lib, &asset.id, &second.file, &[pocket, smooth], &[first.report, second.report]).unwrap();
        assert_eq!(rel, PathBuf::from("model-2/model.glb"));
        assert!(!second.file.exists());
        let asset = lib.load(&asset.id).unwrap();
        assert_eq!(asset.current(Step::Model), Some(rel.as_path()));
        let kept = lib.abs(&asset, &rel);
        assert_eq!(fixed_from(&kept).as_deref(), Some("model-1/model.glb"));
        // The pocket is gone: nothing sits much below the grid any more.
        let m = Glb::read(&kept).unwrap().textured_mesh().unwrap();
        let lowest = m.positions.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
        assert!(lowest > -0.05, "{lowest}");
        // The source model is untouched, and its version is still there.
        assert!(lib.abs(&asset, Path::new("model-1/model.glb")).is_file());
    }
}
