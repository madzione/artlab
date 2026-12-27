//! More views for the multi-view build (docs/four-views.md): Pixal3D's multi-view weights want four pictures
//! on a turntable (front, and the camera turned 90°, 180° and 270° about the vertical), all of one
//! subject at one scale. The back and both sides are drawn by the picture engine from the front
//! picture (docs/four-views.md); here they are framed for the rig ([`stage_front`], [`place_like`]) and
//! checked: a back must show the front's outline mirrored ([`mirror_agreement`]), and a side must
//! face the right way ([`facing_left`]).
//!
//! The renders of a model ([`render`]) were the first way to get the sides (docs/four-views.md); they stay
//! for experiments (`examples/views4.rs`).

use std::path::Path;

use anyhow::{Context, Result};
use glam::DMat4;
use image::{Rgba, RgbaImage, imageops::FilterType};

use crate::pixel_match::{PaintMesh, View};
use crate::view_align::own_colours;

/// The canonical turntable, in degrees. Azimuth 90 is the camera on +x of pixal3d's frame: it
/// sees the subject's left side, the subject facing the left edge of the picture.
pub const AZIMUTHS: [u32; 4] = [0, 90, 180, 270];

/// A drawn view replaces the model's own only when their outlines agree at least this well
/// (intersection over union). Measured (docs/four-views.md): a good back 0.85, a back in another pose 0.66,
/// the heel drawn for a three-quarter photo 0.31.
pub const MIN_OUTLINE_AGREEMENT: f64 = 0.8;

/// A drawn straight front replaces the picture as the front when the picture's outline agrees with
/// it less than this (docs/four-views.md: a picture that already is a front 0.93; a sachet seen from above
/// at 45° 0.63–0.68; a sandal at three-quarters from above 0.29–0.32).
pub const MIN_FRONT_AGREEMENT: f64 = 0.85;

/// A back at least this alike to the front itself ([`sameness`]) is a second front (docs/four-views.md:
/// the sandal's 0.997; real backs up to 0.85, a dress alike all round).
pub const SECOND_FRONT: f64 = 0.93;

/// File name of a view in the rig folder.
pub fn view_name(azimuth: u32) -> String {
    format!("view_{azimuth:03}.png")
}

/// The front camera turned by `azimuth` degrees about the vertical (pixal3d's +z).
pub fn turntable(front: DMat4, azimuth: u32) -> DMat4 {
    DMat4::from_rotation_z((azimuth as f64).to_radians()) * front
}

/// The model's own paint (unlit) as a camera sees it, on a transparent `size`² picture.
pub fn render(mesh: &PaintMesh, texture: &RgbaImage, mesh_scale: f64, cam_to_world: DMat4, fov_x: f64, size: u32) -> RgbaImage {
    let view = View { image: RgbaImage::new(size, size), cam_to_world, fov_x, name: String::new() };
    let (seen, rgb) = own_colours(&view, mesh, &mesh.view_positions(mesh_scale), texture);
    let mut out = RgbaImage::new(size, size);
    for (i, p) in out.pixels_mut().enumerate() {
        if seen[i] {
            *p = Rgba([rgb[i][0], rgb[i][1], rgb[i][2], 255]);
        }
    }
    out
}

/// Bounding box (x0, y0, x1, y1, inclusive) of the opaque pixels.
pub fn bbox(img: &RgbaImage) -> Option<(u32, u32, u32, u32)> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p.0[3] > 128 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    (x0 <= x1).then_some((x0, y0, x1, y1))
}

/// `cutout`'s subject scaled to the height of `target`'s outline and centred on it, on a picture
/// of `target`'s size. Height is what all turntable views share (the cameras are level with each
/// other), so it fixes the scale even when the widths differ.
pub fn place_like(cutout: &RgbaImage, target: &RgbaImage) -> Result<RgbaImage> {
    let (x0, y0, x1, y1) = bbox(cutout).context("the picture is empty after the cut-out")?;
    let (tx0, ty0, tx1, ty1) = bbox(target).context("the model is not visible from this side")?;
    let sub = image::imageops::crop_imm(cutout, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image();
    let scale = (ty1 - ty0 + 1) as f64 / sub.height() as f64;
    let (w, h) = (((sub.width() as f64 * scale).round() as u32).max(1), ((sub.height() as f64 * scale).round() as u32).max(1));
    let sub = image::imageops::resize(&sub, w, h, FilterType::Lanczos3);
    let (cx, cy) = ((tx0 + tx1) as f64 / 2.0, (ty0 + ty1) as f64 / 2.0);
    let mut canvas = RgbaImage::new(target.width(), target.height());
    image::imageops::overlay(&mut canvas, &sub, (cx - w as f64 / 2.0).round() as i64, (cy - h as f64 / 2.0).round() as i64);
    Ok(canvas)
}

/// The front cut-out framed the way pixal3d.cpp frames a single-view picture for its gauge camera
/// (`image_preprocess.cpp`): longer side at most 1024, the subject's box (alpha > 204) centred in
/// an even square 1.1 times its longer side, transparent outside the picture. Built this way, the
/// front of a four-view rig sits exactly where the single-view path would put it.
pub fn stage_front(cutout: &RgbaImage) -> Result<RgbaImage> {
    let mut img = cutout.clone();
    let long = img.width().max(img.height());
    if long > 1024 {
        let s = 1024.0 / long as f64;
        let (w, h) = (((img.width() as f64 * s).floor() as u32).max(1), ((img.height() as f64 * s).floor() as u32).max(1));
        img = image::imageops::resize(&img, w, h, FilterType::Triangle);
    }
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, -1i64, -1i64);
    for (x, y, p) in img.enumerate_pixels() {
        if p.0[3] > 204 {
            (x0, y0, x1, y1) = (x0.min(x as i64), y0.min(y as i64), x1.max(x as i64), y1.max(y as i64));
        }
    }
    anyhow::ensure!(x1 >= x0, "the cut-out is empty");
    let (cx, cy) = ((x0 + x1) as f64 / 2.0, (y0 + y1) as f64 / 2.0);
    let span = (x1 - x0).max(y1 - y0) as f64;
    let half = (((span * 1.1).floor() as i64).max(2) / 2).max(1);
    let (left, top) = ((cx - half as f64).floor() as i64, (cy - half as f64).floor() as i64);
    let size = (2 * half) as u32;
    let mut out = RgbaImage::new(size, size);
    image::imageops::overlay(&mut out, &img, -left, -top);
    Ok(out)
}

/// How well `a`'s outline matches `b`'s seen in a mirror. Two views half a turn apart see the same
/// silhouette mirrored (exactly so for a distant camera; pixal3d's 20° lens is close to that), so
/// the back must match the mirrored front, and the right side the mirrored left.
pub fn mirror_agreement(a: &RgbaImage, b: &RgbaImage) -> f64 {
    outline_agreement(a, &image::imageops::flip_horizontal(b))
}

/// Coarse colour histogram (4 levels per channel) of the opaque pixels in columns `x0..x1`, rows `y0..y1`.
fn colours_in(img: &RgbaImage, x0: u32, x1: u32, y0: u32, y1: u32) -> [f64; 64] {
    let mut h = [0.0; 64];
    let mut n = 0.0;
    let (w, ht) = img.dimensions();
    let (x0, x1) = (x0.min(w), x1.min(w));
    let (y0, y1) = (y0.min(ht), y1.min(ht));
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            if p.0[3] > 128 {
                h[(p.0[0] as usize >> 6) * 16 + (p.0[1] as usize >> 6) * 4 + (p.0[2] as usize >> 6)] += 1.0;
                n += 1.0;
            }
        }
    }
    if n > 0.0 {
        h.iter_mut().for_each(|v| *v /= n);
    }
    h
}

fn overlap(a: &[f64; 64], b: &[f64; 64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.min(*y)).sum()
}

/// Opaque columns of rows `y0..y1`.
fn span_x(img: &RgbaImage, y0: u32, y1: u32) -> Option<(u32, u32)> {
    let (mut x0, mut x1) = (u32::MAX, 0);
    for y in y0..y1.min(img.height()) {
        for x in 0..img.width() {
            if img.get_pixel(x, y).0[3] > 128 {
                (x0, x1) = (x0.min(x), x1.max(x));
            }
        }
    }
    (x0 < x1).then_some((x0, x1 + 1))
}

/// Which way a side view faces, from its colours, band by band down the subject: in a profile the
/// half of a band towards the subject's front shows the front picture's colours of that band (a
/// face), the half towards its back the back picture's (hair). Bands where front and back look
/// alike (armour all round) say little and weigh little. All three pictures must be placed at one
/// height ([`place_like`]). Positive: faces the left edge of the picture (the view from azimuth
/// 90); negative: the right edge (azimuth 270); near 0: undecided.
pub fn facing_left(side: &RgbaImage, front: &RgbaImage, back: &RgbaImage) -> f64 {
    const BANDS: u32 = 12;
    let Some((_, y0, _, y1)) = bbox(front) else { return 0.0 };
    let h = (y1 - y0 + 1).max(BANDS);
    let (mut sum, mut weight) = (0.0, 0.0);
    for k in 0..BANDS {
        let (b0, b1) = (y0 + h * k / BANDS, y0 + h * (k + 1) / BANDS);
        let (Some((fx0, fx1)), Some((bx0, bx1)), Some((sx0, sx1))) = (span_x(front, b0, b1), span_x(back, b0, b1), span_x(side, b0, b1))
        else {
            continue;
        };
        let f = colours_in(front, fx0, fx1, b0, b1);
        let b = colours_in(back, bx0, bx1, b0, b1);
        let d = 1.0 - overlap(&f, &b);
        let mid = (sx0 + sx1) / 2;
        let (l, r) = (colours_in(side, sx0, mid, b0, b1), colours_in(side, mid, sx1, b0, b1));
        sum += d * ((overlap(&l, &f) + overlap(&r, &b)) - (overlap(&l, &b) + overlap(&r, &f)));
        weight += d;
    }
    if weight > 0.0 { sum / weight } else { 0.0 }
}

/// The subject of `cutout`, cropped to its outline, scaled by `scale` and put on a canvas of
/// `front`'s size with its top at the front's top, centred on the front horizontally.
fn put_at(sub: &RgbaImage, scale: f64, front: (u32, u32), top: u32, cx: f64) -> RgbaImage {
    let (w, h) = (((sub.width() as f64 * scale).round() as u32).max(1), ((sub.height() as f64 * scale).round() as u32).max(1));
    let sub = image::imageops::resize(sub, w, h, FilterType::Triangle);
    let mut canvas = RgbaImage::new(front.0, front.1);
    image::imageops::overlay(&mut canvas, &sub, (cx - w as f64 / 2.0).round() as i64, top as i64);
    canvas
}

/// Scales tried around the outline-height scale: 0.7–1.4 times it.
fn scales(base: f64) -> impl Iterator<Item = f64> {
    (0..=70).map(move |k| base * (0.7 + 0.01 * k as f64))
}

/// Whether the subject was cut off by the picture's bottom edge (a bust): its lowest row is a hard,
/// fully opaque straight edge at least a third as wide as the subject. A subject that ends inside
/// the picture fades out over a few rows of the matte's soft alpha (feet, a chest's bottom edge).
pub fn cut_off_at_bottom(img: &RgbaImage) -> bool {
    let Some((x0, _, x1, y1)) = bbox(img) else { return false };
    let (mut hard, mut any) = (0u32, 0u32);
    for x in 0..img.width() {
        let a = img.get_pixel(x, y1).0[3];
        hard += (a >= 250) as u32;
        any += (a > 0) as u32;
    }
    let below_empty = y1 + 1 >= img.height() || (0..img.width()).all(|x| img.get_pixel(x, y1 + 1).0[3] == 0);
    below_empty && any > 0 && hard as f64 >= 0.9 * any as f64 && hard as f64 >= 0.3 * (x1 - x0 + 1) as f64
}

/// Placing by the outline's height ([`place_like`]) assumes both pictures show the whole subject.
/// For a bust cut off by the picture's bottom edge FLUX draws the back and sides with more or less
/// chest below the head, and the heads come out at different sizes: Pixal3D then averages two
/// faces (docs/four-views.md). For such a front these two place a drawn view with its top at the front's
/// top and search the scale (0.7–1.4 times the height-based one); for a whole subject the height
/// is right and is used ([`place_like`]): a search there only finds noise (wood is wood at every
/// height of a chest).
///
/// The back: the scale at which its outline best matches the front's mirrored.
pub fn place_back(cutout: &RgbaImage, front: &RgbaImage) -> Result<RgbaImage> {
    if !cut_off_at_bottom(front) {
        return place_like(cutout, front);
    }
    let (x0, y0, x1, y1) = bbox(cutout).context("the picture is empty after the cut-out")?;
    let (fx0, fy0, fx1, fy1) = bbox(front).context("the front is empty")?;
    let sub = image::imageops::crop_imm(cutout, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image();
    let cx = (fx0 + fx1) as f64 / 2.0;
    let base = (fy1 - fy0 + 1) as f64 / sub.height() as f64;
    let mirrored = image::imageops::flip_horizontal(front);
    let mut best = (f64::MIN, base);
    for scale in scales(base) {
        let a = outline_agreement(&put_at(&sub, scale, front.dimensions(), fy0, cx), &mirrored);
        if a > best.0 {
            best = (a, scale);
        }
    }
    Ok(put_at(&sub, best.1, front.dimensions(), fy0, cx))
}

/// A side: the scale at which each of its rows' colours best match the same row of the front and
/// the (placed) back together; a profile shows the front's colours (a face) and the back's (hair)
/// at each height, so the hair line, chin, shoulders, belt and knees line up.
pub fn place_side(cutout: &RgbaImage, front: &RgbaImage, back: &RgbaImage) -> Result<RgbaImage> {
    if !cut_off_at_bottom(front) {
        return place_like(cutout, front);
    }
    let (x0, y0, x1, y1) = bbox(cutout).context("the picture is empty after the cut-out")?;
    let (fx0, fy0, fx1, fy1) = bbox(front).context("the front is empty")?;
    let sub = image::imageops::crop_imm(cutout, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image();
    let row = |img: &RgbaImage, y: u32| -> Option<[f64; 64]> {
        let h = colours_in(img, 0, img.width(), y, y + 1);
        (h.iter().sum::<f64>() > 0.0).then_some(h)
    };
    // The reference per row: front and back mixed half and half (either alone where only one shows).
    let refs: Vec<Option<[f64; 64]>> = (0..front.height())
        .map(|y| match (row(front, y), row(back, y)) {
            (Some(f), Some(b)) => {
                let mut m = [0.0; 64];
                for i in 0..64 {
                    m[i] = (f[i] + b[i]) / 2.0;
                }
                Some(m)
            }
            (f, b) => f.or(b),
        })
        .collect();
    let sub_rows: Vec<Option<[f64; 64]>> = (0..sub.height()).map(|y| row(&sub, y)).collect();
    let cost = |scale: f64| -> f64 {
        let (mut sum, total) = (0.0, (fy1 - fy0 + 1) as f64);
        for y in fy0..=fy1 {
            let sy = ((y - fy0) as f64 / scale).round() as usize;
            sum += match (&refs[y as usize], sub_rows.get(sy)) {
                (Some(r), Some(Some(s))) => 1.0 - overlap(r, s),
                _ => 1.0, // a row only one of them has
            };
        }
        sum / total
    };
    let base = (fy1 - fy0 + 1) as f64 / sub.height() as f64;
    let best = scales(base).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(base);
    Ok(put_at(&sub, best, front.dimensions(), fy0, (fx0 + fx1) as f64 / 2.0))
}

/// How much a back looks like the front itself, not its mirror: the correlation of their
/// brightness (64² cells, where both are opaque). FLUX sometimes draws the front again when asked
/// for the back ("a second front": the sandal's insole print, the chest's lock); its outline is
/// the front's mirrored by construction, so [`mirror_agreement`] can't see it (docs/four-views.md).
pub fn sameness(back: &RgbaImage, front: &RgbaImage) -> f64 {
    const N: u32 = 64;
    let cells = |img: &RgbaImage| -> Vec<Option<f64>> {
        let small = image::imageops::resize(img, N, N, FilterType::Triangle);
        small.pixels().map(|p| (p.0[3] > 200).then(|| 0.299 * p.0[0] as f64 + 0.587 * p.0[1] as f64 + 0.114 * p.0[2] as f64)).collect()
    };
    let (a, b) = (cells(back), cells(front));
    let pairs: Vec<(f64, f64)> = a.iter().zip(&b).filter_map(|(x, y)| Some(((*x)?, (*y)?))).collect();
    if pairs.len() < 16 {
        return 0.0;
    }
    let n = pairs.len() as f64;
    let (ma, mb) = (pairs.iter().map(|p| p.0).sum::<f64>() / n, pairs.iter().map(|p| p.1).sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in &pairs {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 { 0.0 } else { sab / (saa * sbb).sqrt() }
}

/// Intersection over union of two pictures' outlines (alpha > 128); 0 when both are empty.
pub fn outline_agreement(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let (mut both, mut either) = (0u64, 0u64);
    for (p, q) in a.pixels().zip(b.pixels()) {
        let (p, q) = (p.0[3] > 128, q.0[3] > 128);
        both += (p && q) as u64;
        either += (p || q) as u64;
    }
    if either == 0 { 0.0 } else { both as f64 / either as f64 }
}

/// One picture of the rig and its camera.
pub struct RigView {
    pub azimuth: u32,
    pub image: RgbaImage,
    pub cam_to_world: DMat4,
}

/// Write the pictures and their `transforms.json` (NeRF conventions, row-major, the layout
/// trellis-cli's `--views` and [`crate::pixel_match::load_views`] read).
pub fn write_rig(dir: &Path, views: &[RigView], fov_x: f64, mesh_scale: f64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut frames = Vec::new();
    for v in views {
        let name = view_name(v.azimuth);
        v.image.save(dir.join(&name))?;
        let m = v.cam_to_world;
        let rows: Vec<Vec<f64>> = (0..4).map(|r| (0..4).map(|c| m.col(c)[r]).collect()).collect();
        frames.push(serde_json::json!({"file_path": name, "transform_matrix": rows, "camera_angle_x": fov_x}));
    }
    let meta = serde_json::json!({"camera_angle_x": fov_x, "mesh_scale": mesh_scale, "frames": frames});
    std::fs::write(dir.join("transforms.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel_match::{gauge_camera, load_views};
    use glam::DVec3;

    #[test]
    fn turntable_matches_pixal3d_canonical_rig() {
        // pixal3d.cpp's canonical rig (src/transforms_json.cpp): azimuth 90 sits on +x and
        // looks down −x; 180 sits behind (+y); 270 on −x.
        let pos = |az| turntable(gauge_camera(), az).w_axis.truncate();
        let d = gauge_camera().w_axis.truncate().length();
        assert!((pos(90) - DVec3::new(d, 0.0, 0.0)).length() < 1e-9);
        assert!((pos(180) - DVec3::new(0.0, d, 0.0)).length() < 1e-9);
        assert!((pos(270) - DVec3::new(-d, 0.0, 0.0)).length() < 1e-9);
        // Up stays world +z, and every camera looks at the origin.
        for az in AZIMUTHS {
            let m = turntable(gauge_camera(), az);
            assert!((m.y_axis.truncate() - DVec3::Z).length() < 1e-9);
            let look = -m.z_axis.truncate();
            assert!((look + m.w_axis.truncate().normalize()).length() < 1e-9);
        }
    }

    #[test]
    fn each_camera_sees_its_side_of_the_model() {
        // artlab's upright model faces +z with +y up, so its left side is +x.
        use crate::pixel_match::to_view_space;
        let depth = |az: u32, p: [f32; 3]| {
            let v = View { image: RgbaImage::new(64, 64), cam_to_world: turntable(gauge_camera(), az), fov_x: 0.349, name: String::new() };
            v.project_cam(v.cam_to_world.inverse().transform_point3(to_view_space(p, 1.0))).2
        };
        assert!(depth(0, [0.0, 0.0, 0.5]) < depth(0, [0.0, 0.0, -0.5]), "front camera, front nearer");
        assert!(depth(90, [0.5, 0.0, 0.0]) < depth(90, [-0.5, 0.0, 0.0]), "azimuth 90, the left side nearer");
        assert!(depth(180, [0.0, 0.0, -0.5]) < depth(180, [0.0, 0.0, 0.5]), "azimuth 180, the back nearer");
        assert!(depth(270, [-0.5, 0.0, 0.0]) < depth(270, [0.5, 0.0, 0.0]), "azimuth 270, the right side nearer");
    }

    #[test]
    fn placing_matches_height_and_centre() {
        let mut target = RgbaImage::new(100, 100);
        for y in 20..80 {
            for x in 40..60 {
                target.put_pixel(x, y, Rgba([255, 0, 0, 255]));
            }
        }
        let mut cut = RgbaImage::new(300, 300);
        for y in 0..120 {
            for x in 200..240 {
                cut.put_pixel(x, y, Rgba([0, 255, 0, 255]));
            }
        }
        let placed = place_like(&cut, &target).unwrap();
        assert_eq!(bbox(&placed), Some((40, 20, 59, 79)));
        assert!(outline_agreement(&placed, &target) > 0.95);
        assert_eq!(outline_agreement(&RgbaImage::new(4, 4), &RgbaImage::new(4, 4)), 0.0);
    }

    fn rect(w: u32, h: u32, x: std::ops::Range<u32>, y: std::ops::Range<u32>, c: [u8; 3]) -> RgbaImage {
        let mut img = RgbaImage::new(w, h);
        for yy in y {
            for xx in x.clone() {
                img.put_pixel(xx, yy, Rgba([c[0], c[1], c[2], 255]));
            }
        }
        img
    }

    #[test]
    fn front_is_framed_like_pixal3d() {
        // Box x 50..=149, y 20..=59: span 99, square floor(108.9) = 108, centred on (99.5, 39.5).
        let staged = stage_front(&rect(200, 100, 50..150, 20..60, [9, 9, 9])).unwrap();
        assert_eq!(staged.dimensions(), (108, 108));
        assert_eq!(bbox(&staged), Some((5, 35, 104, 74)));
    }

    #[test]
    fn mirrored_outlines_agree() {
        let mut a = rect(100, 100, 10..40, 10..90, [9, 9, 9]);
        for y in 10..30 {
            for x in 40..70 {
                a.put_pixel(x, y, Rgba([9, 9, 9, 255])); // an arm to one side
            }
        }
        let b = image::imageops::flip_horizontal(&a);
        assert!(mirror_agreement(&a, &b) > 0.999);
        assert!(outline_agreement(&a, &b) < 0.5);
    }

    #[test]
    fn a_side_faces_where_the_front_colours_are() {
        let front = rect(100, 100, 30..70, 0..100, [250, 200, 160]); // a face
        let back = rect(100, 100, 30..70, 0..100, [60, 40, 20]); // hair
        let mut side = rect(100, 100, 40..60, 0..100, [60, 40, 20]);
        for y in 0..100 {
            for x in 40..50 {
                side.put_pixel(x, y, Rgba([250, 200, 160, 255]));
            }
        }
        assert!(facing_left(&side, &front, &back) > 0.9);
        assert!(facing_left(&image::imageops::flip_horizontal(&side), &front, &back) < -0.9);
        // Front and back alike: no say.
        assert!(facing_left(&side, &front, &front).abs() < 1e-9);
    }

    #[test]
    fn a_bust_is_cut_off_and_a_figure_is_not() {
        let bust = rect(100, 100, 20..80, 10..100, [9, 9, 9]);
        assert!(cut_off_at_bottom(&bust));
        let mut figure = rect(100, 100, 20..80, 10..90, [9, 9, 9]);
        for x in 20..80 {
            figure.put_pixel(x, 90, Rgba([9, 9, 9, 120])); // the matte's soft last row
        }
        assert!(!cut_off_at_bottom(&figure));
        let feet = rect(100, 100, 45..55, 10..90, [9, 9, 9]);
        let mut wide = feet.clone();
        image::imageops::overlay(&mut wide, &rect(100, 100, 10..90, 10..50, [9, 9, 9]), 0, 0);
        assert!(!cut_off_at_bottom(&wide), "narrow hard feet under a wide body are not a cut");
    }

    #[test]
    fn a_second_front_is_the_same_picture() {
        let mut front = rect(128, 128, 20..108, 10..120, [40, 40, 40]);
        for y in 30..60 {
            for x in 40..90 {
                front.put_pixel(x, y, Rgba([230, 200, 170, 255])); // a face
            }
        }
        assert!(sameness(&front, &front) > 0.99);
        let back = rect(128, 128, 20..108, 10..120, [40, 40, 40]); // all hair, same outline
        let mut other = back.clone();
        for y in 80..110 {
            for x in 30..100 {
                other.put_pixel(x, y, Rgba([200, 30, 30, 255])); // something else, elsewhere
            }
        }
        assert!(sameness(&back, &front) < SECOND_FRONT, "a plain back is not a second front");
        assert!(sameness(&other, &front) < SECOND_FRONT);
    }

    #[test]
    fn rig_round_trips_through_load_views() {
        let dir = tempfile::tempdir().unwrap();
        let views: Vec<RigView> = AZIMUTHS
            .iter()
            .map(|&az| RigView { azimuth: az, image: RgbaImage::new(8, 8), cam_to_world: turntable(gauge_camera(), az) })
            .collect();
        write_rig(dir.path(), &views, 0.349, 1.0).unwrap();
        let (loaded, scale) = load_views(dir.path()).unwrap();
        assert_eq!((loaded.len(), scale), (4, 1.0));
        for (v, l) in views.iter().zip(&loaded) {
            assert!((v.cam_to_world - l.cam_to_world).abs_diff_eq(DMat4::ZERO, 1e-12));
            assert_eq!(l.name, view_name(v.azimuth));
        }
    }
}
