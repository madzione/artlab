//! Straighten (docs/model-and-refine.md#straighten): Pixal3D builds the model in the picture camera's frame, so a picture taken
//! from a little above or below gives a model tipped back or forward by that angle (prop sheets are stood up the same
//! way in the Split step, docs/props-and-painting.md#prop-sheets). This turns the current 3D model upright as a new Model version: the
//! mesh, and the cameras of its pictures with it, so Pixel Match, Fix a spot, hero face and everything after still line up.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Library, StepState};
use artlab_geo::glb::Glb;
use artlab_geo::sheet::{TILT_X_LIMIT, TILT_Z_LIMIT, best_pitch, tilt};

use super::fix::copy_dir;

/// The tilt (degrees about x, then about the depth axis z) that stands `model` up: the tip about x with the tightest
/// bounding box, as for a sheet's props (the camera's height tips a model about x; a roll is left to the person).
/// Right for most props; a lopsided shape may need a nudge.
pub fn straighten_guess(model: &Path) -> Result<(f32, f32)> {
    let glb = Glb::read(model)?;
    let mut points = Vec::new();
    for i in glb.attribute_accessors("POSITION") {
        points.extend(glb.read_vec3(i)?);
    }
    ensure!(!points.is_empty(), "{} has no vertices", model.display());
    Ok((best_pitch(&points), 0.0))
}

/// Turn the asset's current 3D model by `x_deg` about x (tips it forward or back) and `z_deg` about the depth axis
/// (rolls it sideways), keeping it as the next Model version. Returns the new file, relative to the asset folder.
pub fn straighten(lib: &Library, asset_id: &str, x_deg: f32, z_deg: f32) -> Result<PathBuf> {
    ensure!(x_deg.abs() <= TILT_X_LIMIT && z_deg.abs() <= TILT_Z_LIMIT, "Straighten turns at most ±{TILT_X_LIMIT}° and ±{TILT_Z_LIMIT}°.");
    ensure!(x_deg != 0.0 || z_deg != 0.0, "Nothing to turn: both angles are 0°.");
    let mut asset = lib.load(asset_id)?;
    let source_rel = asset.current(Step::Model).context("This asset has no 3D model")?.to_path_buf();
    let source = lib.abs(&asset, &source_rel);
    let m = tilt(x_deg, z_deg);
    let mut glb = Glb::read(&source)?;
    artlab_geo::frame::rotate(&mut glb, &m)?;
    let dir_rel = lib.next_version_path(&asset, Step::Model, "");
    let dir = lib.abs(&asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let out = dir.join("model.glb");
    glb.write(&out)?;
    // The pictures, with their cameras turned like the model.
    let views = source.with_extension("svviews");
    if views.is_dir() {
        let to = out.with_extension("svviews");
        copy_dir(&views, &to)?;
        let path = to.join("transforms.json");
        if path.is_file() {
            let mut t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            artlab_geo::frame::rotate_cameras(&mut t, &m)?;
            std::fs::write(&path, serde_json::to_string_pretty(&t)?)?;
        }
    }
    let note = source.with_file_name("views.json");
    if note.is_file() {
        std::fs::copy(&note, dir.join("views.json"))?;
    }
    let old = Record::read(&source);
    let mut settings = old.as_ref().map(|r| r.settings.clone()).filter(|s| s.is_object()).unwrap_or_else(|| serde_json::json!({}));
    settings["straightened_from"] = serde_json::json!(source_rel);
    settings["straighten"] = serde_json::json!({ "x": x_deg, "z": z_deg });
    let mut rec = Record::new("model", "artlab Straighten", FileRef::of(&out)?, &[], settings);
    if let Some(old) = &old {
        // What the source was built from stays its input (so it is still flagged when a newer picture comes).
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

/// Whether the model was straightened (it has no engine data of its own), and from which.
pub fn straightened_from(model: &Path) -> Option<String> {
    Record::read(model)?.settings.get("straightened_from")?.as_str().map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::plan::{Have, Want};

    #[test]
    fn straightens_a_model_and_its_cameras_into_a_new_version() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Prop, "a box", "p", 1, vec![Step::Model]).unwrap();
        let src = lib.dir(&a.id).join("model-1");
        std::fs::create_dir_all(src.join("model.svviews")).unwrap();
        let positions = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.1], [0.0, 1.0, -0.2]];
        let triangle = Glb::from_textured(artlab_geo::glb::TexturedGlb {
            name: "model",
            positions: &positions,
            normals: &[[0.0, 0.0, 1.0]; 3],
            tangents: None,
            uvs: &[[0.0, 0.0]; 3],
            indices: &[0, 1, 2],
            base_color: None,
            metal_rough: None,
            normal_map: None,
            metallic: 0.0,
            roughness: 1.0,
        });
        triangle.write(&src.join("model.glb")).unwrap();
        let cam = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.8], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let t = serde_json::json!({ "camera_angle_x": 0.35, "frames": [{ "file_path": "input.png", "transform_matrix": cam }] });
        std::fs::write(src.join("model.svviews/transforms.json"), t.to_string()).unwrap();
        lib.set_step(&mut a, Step::Model, StepState::Done, Some("model-1/model.glb".into()), None).unwrap();

        let rel = straighten(&lib, &a.id, 20.0, 0.0).unwrap();
        assert_eq!(rel, PathBuf::from("model-2/model.glb"));
        let out = lib.dir(&a.id).join(&rel);
        assert_eq!(straightened_from(&out).as_deref(), Some("model-1/model.glb"));
        let before = Glb::read(&src.join("model.glb")).unwrap();
        let after = Glb::read(&out).unwrap();
        let p0 = before.read_vec3(before.attribute_accessors("POSITION")[0]).unwrap();
        let p1 = after.read_vec3(after.attribute_accessors("POSITION")[0]).unwrap();
        for (a, b) in p0.iter().zip(&p1) {
            let want = artlab_geo::sheet::apply(&tilt(20.0, 0.0), *a);
            assert!((0..3).all(|k| (want[k] - b[k]).abs() < 1e-5));
        }
        let turned: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.with_extension("svviews").join("transforms.json")).unwrap()).unwrap();
        assert_ne!(turned["frames"][0]["transform_matrix"], t["frames"][0]["transform_matrix"]);
        assert_eq!(lib.load(&a.id).unwrap().current(Step::Model), Some(rel.as_path()));
        assert!(straighten(&lib, &a.id, 0.0, 0.0).is_err());
    }
}
