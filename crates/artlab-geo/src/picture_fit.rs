//! A model built without a camera (VecShape → Direct3D-V3, docs/model-and-refine.md#vecshape--direct3d-v3) placed so that pixal3d's
//! single-view gauge camera ([`gauge_camera`], 20°, 2.836 units away) sees it where the staged picture shows it
//! ([`crate::views::stage_front`]). Then Pixel Match, Refine detail and the Texture step read its camera like a Pixal3D
//! model's (`model.svviews`).
//!
//! VecShape keeps artlab's axes (y up, front +z) but turns the subject to face the front: a chair or a blaster seen
//! from three quarters comes out facing +z (docs/model-and-refine.md#the-chain). So the fit also finds the turn: the model's yaw (about
//! its up axis) and pitch (the camera above it), first on a coarse grid of angles, each with its outlines' boxes
//! matched (a few rounds, the lens is not quite orthographic), then angles, scale and offset are polished on the
//! outlines' overlap. The model keeps facing the front; the turn goes into the camera ([`PictureFit::camera`]).
//! The depth is centred on the origin, as Pixal3D's models are.

use anyhow::{Context, Result};
use glam::{DMat3, DMat4, DVec3};
use image::RgbaImage;

use crate::mesh::V3;
use crate::pixel_match::{View, gauge_camera, rasterize, to_view_space};

/// pixal3d.cpp's field of view (radians), the gauge camera's.
pub const FOV: f64 = 0.349_065_850_398_865_9;

/// The outlines are compared at this size (pixels per side).
pub const FIT_PX: u32 = 384;

/// How the model was placed: p' = scale · p + offset, then seen by [`PictureFit::camera`], and how well its outline
/// then covers the picture's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PictureFit {
    pub scale: f32,
    pub offset: V3,
    /// The model's turn about its up axis (degrees, positive turns its front to the camera's right) and the camera's
    /// height above it (degrees): both 0 for a picture straight from the front.
    pub yaw: f32,
    pub pitch: f32,
    /// Intersection over union of the two outlines.
    pub iou: f64,
}

/// Turn a point by `yaw` about y, then `pitch` about x (degrees; glTF axes).
pub fn turn(yaw: f64, pitch: f64) -> DMat3 {
    DMat3::from_rotation_x(pitch.to_radians()) * DMat3::from_rotation_y(yaw.to_radians())
}

/// glTF axes to pixal3d's view space: (x, y, z) → (x, −z, y), as [`to_view_space`].
fn view_axes() -> DMat3 {
    DMat3::from_cols(DVec3::X, DVec3::Z, -DVec3::Y)
}

impl PictureFit {
    /// The camera (camera to world, pixal3d's view space) that sees the placed model as the gauge camera sees it
    /// turned: the gauge camera turned back by the model's turn.
    pub fn camera(&self) -> DMat4 {
        let t = view_axes() * turn(self.yaw as f64, self.pitch as f64) * view_axes().inverse();
        DMat4::from_mat3(t.inverse()) * gauge_camera()
    }
}

/// The gauge camera's view at `size`².
pub fn gauge_view(size: u32) -> View {
    View { image: RgbaImage::new(size, size), cam_to_world: gauge_camera(), fov_x: FOV, name: "input.png".into() }
}

/// Which pixels of `view` the mesh covers, placed by `s` and `t`. The triangles are drawn in parallel slices (only
/// coverage counts, not which is nearest).
pub fn silhouette(view: &View, positions: &[V3], triangles: &[[u32; 3]], s: f64, t: DVec3) -> Vec<bool> {
    use rayon::prelude::*;
    let w2c = view.cam_to_world.inverse();
    let px: Vec<(f64, f64, f64)> = positions
        .par_iter()
        .map(|p| {
            let q = [(s * p[0] as f64 + t.x) as f32, (s * p[1] as f64 + t.y) as f32, (s * p[2] as f64 + t.z) as f32];
            view.project_cam(w2c.transform_point3(to_view_space(q, 1.0)))
        })
        .collect();
    let (w, h) = (view.image.width(), view.image.height());
    let n = (w * h) as usize;
    let slice = triangles.len().div_ceil(rayon::current_num_threads().max(1) * 2).max(1);
    triangles
        .par_chunks(slice)
        .map(|part| {
            let r = rasterize(
                part.len(),
                |i| {
                    let [a, b, c] = part[i].map(|k| px[k as usize]);
                    ([[a.0, a.1], [b.0, b.1], [c.0, c.1]], [a.2, b.2, c.2])
                },
                w,
                h,
            );
            (0..n).map(|i| r.seen(i)).collect::<Vec<bool>>()
        })
        .reduce(
            || vec![false; n],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x |= y);
                a
            },
        )
}

/// The picture's matte at `size`², resized (alpha over one half counts).
pub fn picture_mask(staged: &RgbaImage, size: u32) -> Vec<bool> {
    let small = image::imageops::resize(staged, size, size, image::imageops::FilterType::Triangle);
    small.pixels().map(|p| p.0[3] > 127).collect()
}

/// Box of the set pixels: (x0, y0, x1, y1) with x1, y1 one past the last.
fn bounds(mask: &[bool], size: u32) -> Option<[f64; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
        let (x, y) = (i as u32 % size, i as u32 / size);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    (x1 > x0).then_some([x0 as f64, y0 as f64, x1 as f64, y1 as f64])
}

pub fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut both, mut any) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        both += (*x && *y) as usize;
        any += (*x || *y) as usize;
    }
    if any == 0 { 0.0 } else { both as f64 / any as f64 }
}

fn bbox3(p: &[V3]) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for v in p {
        let v = DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Fit scale and offset so the mesh's outline under the gauge camera covers `staged`'s matte; returns the fit without
/// moving anything. `staged` is the picture as [`crate::views::stage_front`] frames it.
/// Scale and offset for points already turned: the boxes matched, then (with `polish`) the overlap polished.
fn place_turned(view: &View, want: &[bool], wb: [f64; 4], positions: &[V3], triangles: &[[u32; 3]], polish: bool) -> Result<PictureFit> {
    let n = FIT_PX;
    let (lo, hi) = bbox3(positions);
    anyhow::ensure!(lo.x.is_finite() && hi.x > lo.x, "the model is empty");
    let c = 0.5 * (lo + hi);
    // World units per pixel in the plane through the origin.
    let d0 = gauge_camera().w_axis.truncate().length();
    let wpp = d0 / view.focal_px();
    let half = n as f64 / 2.0;
    let centre = |b: &[f64; 4]| (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]));
    let (wx, wy) = centre(&wb);
    let mut s = (wb[2] - wb[0]).max(wb[3] - wb[1]) * wpp / (hi.x - lo.x).max(hi.y - lo.y);
    // The model's box centre goes to the picture's box centre, its depth to the origin.
    let mut m = DVec3::new((wx - half) * wpp, -(wy - half) * wpp, 0.0);
    let place = |s: f64, m: DVec3| m - s * c;
    for _ in 0..6 {
        let got = silhouette(view, positions, triangles, s, place(s, m));
        let Some(gb) = bounds(&got, n) else {
            s *= 0.5;
            continue;
        };
        let ratio = 0.5 * ((wb[2] - wb[0]) / (gb[2] - gb[0]) + (wb[3] - wb[1]) / (gb[3] - gb[1]));
        let (gx, gy) = centre(&gb);
        m.x += (wx - gx) * wpp;
        m.y -= (wy - gy) * wpp;
        s *= ratio;
    }
    // Polish on the overlap: scale in 1 % steps, offsets in pixels, halved four times.
    let score = |s: f64, m: DVec3| iou(&silhouette(view, positions, triangles, s, place(s, m)), want);
    let mut best = score(s, m);
    let (mut ds, mut dm) = (0.01, wpp);
    for _ in 0..if polish { 4 } else { 0 } {
        let mut moved = true;
        while moved {
            moved = false;
            for (k, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)] {
                let (s2, mut m2) = (if k == 0 { s * (1.0 + sign * ds) } else { s }, m);
                match k {
                    1 => m2.x += sign * dm,
                    2 => m2.y += sign * dm,
                    _ => {}
                }
                let v = score(s2, m2);
                if v > best + 1e-6 {
                    (best, s, m, moved) = (v, s2, m2, true);
                }
            }
        }
        ds /= 2.0;
        dm /= 2.0;
    }
    let t = place(s, m);
    Ok(PictureFit { scale: s as f32, offset: [t.x as f32, t.y as f32, t.z as f32], yaw: 0.0, pitch: 0.0, iou: best })
}

/// Yaws tried first (degrees): the side of the subject the picture shows most, front or a side.
const YAWS: [f64; 13] = [-90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0];
/// Pitches tried first (degrees): straight on to well above.
const PITCHES: [f64; 3] = [0.0, 15.0, 30.0];
/// A turn must beat the straight-on fit's overlap by this much: a front and a mirrored three-quarter view can have
/// nearly the same outline.
const TURN_MARGIN: f64 = 0.02;

/// Where the gauge camera saw the model: turn, scale and offset (see the module doc).
pub fn fit(positions: &[V3], triangles: &[[u32; 3]], staged: &RgbaImage) -> Result<PictureFit> {
    use rayon::prelude::*;
    let n = FIT_PX;
    let view = gauge_view(n);
    let want = picture_mask(staged, n);
    let wb = bounds(&want, n).context("the picture's cut-out is empty")?;
    let turned = |yaw: f64, pitch: f64| -> Vec<V3> {
        let r = turn(yaw, pitch);
        positions
            .par_iter()
            .map(|p| {
                let q = r * DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                [q.x as f32, q.y as f32, q.z as f32]
            })
            .collect()
    };
    let rough = |yaw: f64, pitch: f64| -> Result<PictureFit> {
        let f = place_turned(&view, &want, wb, &turned(yaw, pitch), triangles, false)?;
        Ok(PictureFit { yaw: yaw as f32, pitch: pitch as f32, ..f })
    };
    let straight = rough(0.0, 0.0)?;
    let mut best = straight;
    for &pitch in &PITCHES {
        for &yaw in &YAWS {
            let f = rough(yaw, pitch)?;
            if f.iou > best.iou {
                best = f;
            }
        }
    }
    if best.iou < straight.iou + TURN_MARGIN {
        best = straight;
    }
    // Polish the turn: steps of 7.5° halved twice, the boxes matched at each.
    if (best.yaw, best.pitch) != (0.0, 0.0) {
        let mut step = 7.5;
        for _ in 0..3 {
            let mut moved = true;
            while moved {
                moved = false;
                for (dy, dp) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                    let (yaw, pitch) = (best.yaw as f64 + dy, best.pitch as f64 + dp);
                    if !(-60.0..=60.0).contains(&pitch) {
                        continue;
                    }
                    let f = rough(yaw, pitch)?;
                    if f.iou > best.iou + 1e-6 {
                        (best, moved) = (f, true);
                    }
                }
            }
            step /= 2.0;
        }
    }
    let (yaw, pitch) = (best.yaw, best.pitch);
    let f = place_turned(&view, &want, wb, &turned(yaw as f64, pitch as f64), triangles, true)?;
    // The placement found for the turned points, as one for the model itself: turned · (s·p) + t = turned · (s·p + turned⁻¹·t).
    let back = turn(yaw as f64, pitch as f64).inverse() * DVec3::new(f.offset[0] as f64, f.offset[1] as f64, f.offset[2] as f64);
    Ok(PictureFit { offset: [back.x as f32, back.y as f32, back.z as f32], yaw, pitch, ..f })
}

/// [`fit`], then the mesh moved there.
pub fn fit_into_picture(positions: &mut [V3], triangles: &[[u32; 3]], staged: &RgbaImage) -> Result<PictureFit> {
    let f = fit(positions, triangles, staged)?;
    for p in positions.iter_mut() {
        for k in 0..3 {
            p[k] = f.scale * p[k] + f.offset[k];
        }
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box with corners `lo`, `hi`, as triangles.
    fn cuboid(lo: V3, hi: V3) -> (Vec<V3>, Vec<[u32; 3]>) {
        let p: Vec<V3> = (0..8)
            .map(|i| {
                [if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }]
            })
            .collect();
        let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        (p, quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect())
    }

    #[test]
    fn finds_where_the_camera_saw_it() {
        // An L-shaped model (two boxes) seen through the gauge camera at a known place: that outline is the picture.
        let (mut p, mut t) = cuboid([-1.0, -2.0, -0.5], [0.0, 2.0, 0.5]);
        let (p2, t2) = cuboid([0.0, -2.0, -0.5], [1.5, -1.0, 0.5]);
        let off = p.len() as u32;
        p.extend(p2);
        t.extend(t2.into_iter().map(|f| f.map(|k| k + off)));
        let (s0, t0) = (0.2, DVec3::new(0.05, -0.03, 0.0));
        let size = 768;
        let seen = silhouette(&gauge_view(size), &p, &t, s0, t0);
        let staged =
            RgbaImage::from_fn(size, size, |x, y| image::Rgba([200, 200, 200, if seen[(y * size + x) as usize] { 255 } else { 0 }]));
        let f = fit(&p, &t, &staged).unwrap();
        assert!((f.scale as f64 / s0 - 1.0).abs() < 0.02, "scale {} vs {s0}", f.scale);
        // the box centre (0.25, 0, 0) lands where it was, depth centred
        let c = [0.25 * f.scale + f.offset[0], f.offset[1], f.offset[2]];
        let want = [0.25 * s0 + t0.x, t0.y, 0.0];
        for k in 0..3 {
            assert!((c[k] as f64 - want[k]).abs() < 0.004, "centre {c:?} vs {want:?}");
        }
        assert!(f.iou > 0.97, "iou {}", f.iou);
    }

    #[test]
    fn finds_the_turn_and_the_camera_sees_it() {
        // A lopsided model (a post, a foot to its right, a beam towards the front) turned by 35° and seen from 15°
        // above: the fit finds that turn, and its camera sees the placed (unturned) model as the picture shows it.
        let mut p = vec![];
        let mut t = vec![];
        for (lo, hi) in [([-0.3, -2.0, -0.3], [0.3, 2.0, 0.3]), ([0.3, -2.0, -0.3], [1.5, -1.4, 0.3]), ([-0.3, 0.8, 0.3], [0.3, 1.4, 2.0])]
        {
            let (p2, t2) = cuboid(lo, hi);
            let off = p.len() as u32;
            p.extend(p2);
            t.extend(t2.into_iter().map(|f| f.map(|k| k + off)));
        }
        let r = turn(35.0, 15.0);
        let turned: Vec<V3> = p
            .iter()
            .map(|q| {
                let v = r * DVec3::new(q[0] as f64, q[1] as f64, q[2] as f64);
                [v.x as f32, v.y as f32, v.z as f32]
            })
            .collect();
        let size = 768;
        let seen = silhouette(&gauge_view(size), &turned, &t, 0.2, DVec3::new(0.02, 0.01, 0.0));
        let staged =
            RgbaImage::from_fn(size, size, |x, y| image::Rgba([200, 200, 200, if seen[(y * size + x) as usize] { 255 } else { 0 }]));
        let f = fit(&p, &t, &staged).unwrap();
        assert!(f.iou > 0.93, "{f:?}");
        assert!((f.yaw - 35.0).abs() < 6.0 && (f.pitch - 15.0).abs() < 6.0, "{f:?}");
        // the placed model through the fitted camera
        let placed: Vec<V3> = p.iter().map(|q| std::array::from_fn(|k| f.scale * q[k] + f.offset[k])).collect();
        let cam = View { cam_to_world: f.camera(), ..gauge_view(size) };
        let again = silhouette(&cam, &placed, &t, 1.0, DVec3::ZERO);
        assert!(iou(&again, &seen) > 0.93, "through the camera: {}", iou(&again, &seen));
    }
}
