//! Which way up a model file is. artlab's models follow glTF: y up, the front towards +z. pixal3d.cpp's `post-replay` writes its
//! meshes with z up and the front towards −y, so they lie on their back until they are turned by a quarter. A turn keeps
//! triangles and normals pointing outwards, which swapping two axes wouldn't.

use anyhow::{Result, ensure};

use crate::glb::Glb;

pub const FRAME_KEY: &str = "artlab_frame";
pub const FRAME_UPRIGHT: &str = "y-up-front-z";

/// The same point with y up instead of z.
pub fn from_z_up([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, -z, y]
}

/// Stand up a GLB `post-replay` wrote, and note in the file that this was done. Fails on a file that was turned before or whose
/// nodes move the mesh, which `post-replay` never writes.
pub fn stand_up(glb: &mut Glb) -> Result<()> {
    ensure!(glb.json["asset"]["extras"].get(FRAME_KEY).is_none(), "this model was turned upright before");
    ensure!(!glb.has_node_transforms(), "this model's nodes are placed by transforms: it isn't one post-replay wrote");
    for (name, floats) in [("POSITION", 3), ("NORMAL", 3), ("TANGENT", 4)] {
        for accessor in glb.attribute_accessors(name) {
            glb.map_rows(accessor, floats, from_z_up)?;
            if name == "POSITION" {
                glb.refresh_bounds(accessor)?;
            }
        }
    }
    glb.stamp("artlab", &[(FRAME_KEY, FRAME_UPRIGHT.into())]);
    Ok(())
}

/// Turn a model about its origin by the rotation `m` (artlab's upright frame): positions, normals and tangents.
/// Straighten uses it to stand up a model Pixal3D built tipped back (a picture taken from above).
pub fn rotate(glb: &mut Glb, m: &crate::sheet::Mat3) -> Result<()> {
    ensure!(!glb.has_node_transforms(), "GLB has node transforms; expected a model with its mesh in place");
    let turn = |p: [f32; 3]| crate::sheet::apply(m, p);
    for i in glb.attribute_accessors("POSITION") {
        glb.map_rows(i, 3, turn)?;
        glb.refresh_bounds(i)?;
    }
    for i in glb.attribute_accessors("NORMAL") {
        glb.map_rows(i, 3, turn)?;
    }
    for i in glb.attribute_accessors("TANGENT") {
        glb.map_rows(i, 4, turn)?;
    }
    Ok(())
}

/// Turn the cameras of a model's `transforms.json` (`model.svviews/`, pixal3d.cpp's frame) by the rotation `m` that
/// [`rotate`] gave the model in artlab's upright frame, so every picture still lands on the same spot of the turned
/// model (Pixel Match, Fix a spot, hero face).
pub fn rotate_cameras(transforms: &mut serde_json::Value, m: &crate::sheet::Mat3) -> Result<()> {
    // Upright → camera frame is (x, y, z) → (x, −z, y) (`pixel_match::to_view_space`); the turn there is M·m·Mᵀ.
    let up_to_view: crate::sheet::Mat3 = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let view_to_up: crate::sheet::Mat3 = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    let r = crate::sheet::mul(&up_to_view, &crate::sheet::mul(m, &view_to_up));
    let frames = transforms.get_mut("frames").and_then(|f| f.as_array_mut());
    let frames = frames.ok_or_else(|| anyhow::anyhow!("transforms.json has no frames"))?;
    for frame in frames {
        let rows =
            frame.get("transform_matrix").and_then(|t| t.as_array()).ok_or_else(|| anyhow::anyhow!("frame without transform_matrix"))?;
        ensure!(rows.len() == 4, "transform_matrix must be 4x4");
        let mut c = [[0.0f64; 4]; 4];
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_array().ok_or_else(|| anyhow::anyhow!("bad matrix row"))?;
            ensure!(row.len() == 4, "transform_matrix must be 4x4");
            for (j, v) in row.iter().enumerate() {
                c[i][j] = v.as_f64().ok_or_else(|| anyhow::anyhow!("bad matrix value"))?;
            }
        }
        // Row-major, column vectors: the turned camera is R·C (its rotation and its position turn alike).
        let mut out = c;
        for i in 0..3 {
            for j in 0..4 {
                out[i][j] = (0..3).map(|k| r[i][k] as f64 * c[k][j]).sum();
            }
        }
        frame["transform_matrix"] = serde_json::json!(out);
    }
    Ok(())
}

/// Put a model with its middle over the origin and its lowest point on the floor. Returns how tall it is.
pub fn ground_and_centre(glb: &mut Glb) -> Result<f32> {
    let (lo, hi) = glb.bounds()?;
    let origin = [(lo[0] + hi[0]) / 2.0, lo[1], (lo[2] + hi[2]) / 2.0];
    for accessor in glb.attribute_accessors("POSITION") {
        glb.map_rows(accessor, 3, |p| std::array::from_fn(|k| p[k] - origin[k]))?;
        glb.refresh_bounds(accessor)?;
    }
    Ok(hi[1] - lo[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::tests::triangle;

    #[test]
    fn turned_cameras_see_the_turned_model_where_they_saw_it() {
        use crate::pixel_match::to_view_space;
        let m = crate::sheet::tilt(25.0, -7.0);
        let cam =
            glam::DMat4::from_cols_array_2d(&[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.3, -2.8, 0.1, 1.0]]);
        let rows = cam.transpose().to_cols_array_2d();
        let mut t = serde_json::json!({ "frames": [{ "file_path": "input.png", "transform_matrix": rows }] });
        rotate_cameras(&mut t, &m).unwrap();
        let turned: [[f64; 4]; 4] = serde_json::from_value(t["frames"][0]["transform_matrix"].clone()).unwrap();
        let turned = glam::DMat4::from_cols_array_2d(&turned).transpose();
        for p in [[0.1f32, 0.4, -0.2], [-0.3, 0.0, 0.25], [0.0, 0.9, 0.0]] {
            let before = cam.inverse().transform_point3(to_view_space(p, 1.0));
            let after = turned.inverse().transform_point3(to_view_space(crate::sheet::apply(&m, p), 1.0));
            assert!((before - after).length() < 1e-5, "{before} vs {after}");
        }
    }

    #[test]
    fn a_model_is_stood_up_once() {
        let mut g = triangle();
        let (corners, normals) = (g.read_vec3(0).unwrap(), g.read_vec3(1).unwrap());
        stand_up(&mut g).unwrap();
        // What pointed up along z points up along y, and nothing is mirrored.
        assert_eq!(g.read_vec3(0).unwrap(), corners.into_iter().map(from_z_up).collect::<Vec<_>>());
        assert_eq!(g.read_vec3(1).unwrap(), normals.into_iter().map(from_z_up).collect::<Vec<_>>());
        let turn = glam::Mat3::from_cols_array_2d(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(from_z_up));
        assert_eq!(turn.determinant(), 1.0);
        assert!(g.bounds().unwrap().1[2] > 0.0, "the bounds follow");
        assert!(stand_up(&mut g).unwrap_err().to_string().contains("before"));
    }

    #[test]
    fn a_model_is_put_on_the_floor() {
        let mut g = triangle();
        let tall = ground_and_centre(&mut g).unwrap();
        let (lo, hi) = g.bounds().unwrap();
        assert_eq!((lo[1], hi[1]), (0.0, tall));
        assert_eq!((lo[0], lo[2]), (-hi[0], -hi[2]));
    }
}
