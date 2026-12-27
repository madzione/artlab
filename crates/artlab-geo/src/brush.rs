//! What the picture brush does to pictures (docs/images-for-3d.md#the-brush). A picture model draws the whole picture again and
//! never returns the pixels it was given. So the brush shows it the picture with the painted area blanked, and takes over only
//! that area from what comes back, with a soft edge.

use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage, imageops::FilterType};
use rayon::prelude::*;

/// The area to redraw reaches this far past the stroke, in pixels: a stroke is never exact.
pub const GROW_PX: u32 = 6;
/// Width of the soft edge outside that area.
pub const FEATHER_PX: f32 = 3.0;
/// What the area is blanked with. Shown the old pixels, the model draws them again.
pub const GUIDE_GREY: u8 = 200;
/// Steps and strength of a FLUX.2 klein brush run.
pub const STEPS: u32 = 8;
pub const STRENGTH: f32 = 0.9;
/// Behind a cut-out when a model that knows no transparency sees it.
pub const BACKDROP_GREY: u8 = 236;

/// What to draw, tied to the picture around it.
pub fn prompt(instruction: &str) -> String {
    let words = instruction.split_whitespace().collect::<Vec<_>>().join(" ");
    let words = words.trim_end_matches(['.', ' ']);
    format!(
        "{words}. Fill the blank grey area with it, in the same style and light as the rest of the picture. Leave everything else as it is."
    )
}

/// A cut-out on a flat grey.
pub fn on_grey(rgba: &RgbaImage, grey: u8) -> RgbImage {
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        Rgb([r, g, b].map(|c| mix(grey, c, a)))
    })
}

/// Any picture without transparency. What hides under see-through pixels is often black, so those become the backdrop's grey.
pub fn opaque(img: &image::DynamicImage) -> RgbImage {
    if img.color().has_alpha() { on_grey(&img.to_rgba8(), BACKDROP_GREY) } else { img.to_rgb8() }
}

/// From `a` to `b` by `t` out of 255.
fn mix(a: u8, b: u8, t: u8) -> u8 {
    let t = t as u32;
    ((a as u32 * (255 - t) + b as u32 * t + 127) / 255) as u8
}

/// How far each pixel is from the nearest one that is more than half white, or infinity beyond `reach` pixels.
fn distance(mask: &GrayImage, reach: u32) -> Vec<f32> {
    let (w, h, r) = (mask.width() as usize, mask.height() as usize, reach as usize);
    // Along each row first; the nearest pixel of all is then the nearest among the rows around.
    let along: Vec<u32> = mask
        .as_raw()
        .par_chunks(w.max(1))
        .flat_map_iter(|row| {
            let mut d = vec![u32::MAX; w];
            for (x, _) in row.iter().enumerate().filter(|(_, v)| **v > 127) {
                for (i, d) in d.iter_mut().enumerate().take(x + r + 1).skip(x.saturating_sub(r)) {
                    *d = (*d).min(i.abs_diff(x) as u32);
                }
            }
            d
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(r)..(y + r + 1).min(h))
                .filter(|row| along[row * w + x] != u32::MAX)
                .map(|row| (row.abs_diff(y) as f32).hypot(along[row * w + x] as f32))
                .filter(|d| *d <= reach as f32)
                .fold(f32::INFINITY, f32::min)
        })
        .collect()
}

/// The area to redraw for a stroke (white, at any size) on a picture of `w`×`h`, black and white.
pub fn grown_mask(stroke: &GrayImage, w: u32, h: u32) -> GrayImage {
    let fitted = if stroke.dimensions() == (w, h) { stroke.clone() } else { image::imageops::resize(stroke, w, h, FilterType::Triangle) };
    let far = distance(&fitted, GROW_PX);
    GrayImage::from_fn(w, h, |x, y| Luma([if far[(y * w + x) as usize].is_finite() { 255 } else { 0 }]))
}

/// How much of the redrawn picture to take where: all of it in the area, less and less just outside.
pub fn feathered(grown: &GrayImage) -> GrayImage {
    let far = distance(grown, FEATHER_PX.ceil() as u32);
    let w = grown.width();
    GrayImage::from_fn(w, grown.height(), |x, y| {
        let share = 1.0 - far[(y * w + x) as usize] / (FEATHER_PX + 1.0);
        Luma([(share.max(0.0) * 255.0).round() as u8])
    })
}

/// The picture with the area to redraw blanked.
pub fn guide(picture: &RgbImage, grown: &GrayImage) -> RgbImage {
    let mut out = picture.clone();
    out.pixels_mut().zip(grown.pixels()).filter(|(_, m)| m.0[0] > 127).for_each(|(p, _)| *p = Rgb([GUIDE_GREY; 3]));
    out
}

/// `drawn` where `share` is white, `original` where it is black, untouched to the bit.
pub fn blend_in(original: &RgbImage, drawn: &RgbImage, share: &GrayImage) -> RgbImage {
    let mut out = original.clone();
    for ((o, d), s) in out.pixels_mut().zip(drawn.pixels()).zip(share.pixels()) {
        (0..3).for_each(|c| o.0[c] = mix(o.0[c], d.0[c], s.0[0]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot() -> GrayImage {
        let mut m = GrayImage::new(40, 30);
        m.put_pixel(20, 15, Luma([255]));
        m
    }

    #[test]
    fn a_stroke_grows_to_a_round_area_with_a_soft_edge() {
        let area = grown_mask(&dot(), 40, 30);
        let inside = |x: u32, y: u32| area.get_pixel(x, y).0[0] == 255;
        assert!(inside(26, 15) && inside(20, 9) && !inside(27, 15) && !inside(26, 21));
        let soft = feathered(&area);
        let row: Vec<u8> = (26..32).map(|x| soft.get_pixel(x, 15).0[0]).collect();
        assert_eq!(row, [255, 191, 128, 64, 0, 0]);
        // A stroke drawn on a smaller view of the picture lands in the same place.
        let doubled = grown_mask(&dot(), 80, 60);
        assert!(doubled.get_pixel(41, 31).0[0] == 255 && doubled.get_pixel(20, 15).0[0] == 0);
    }

    #[test]
    fn only_the_area_changes() {
        let area = grown_mask(&dot(), 40, 30);
        let before = RgbImage::from_fn(40, 30, |x, y| Rgb([x as u8, y as u8, 77]));
        let shown = guide(&before, &area);
        assert_eq!((shown.get_pixel(20, 15).0, shown.get_pixel(5, 5)), ([GUIDE_GREY; 3], before.get_pixel(5, 5)));
        let after = blend_in(&before, &RgbImage::from_pixel(40, 30, Rgb([200, 10, 30])), &feathered(&area));
        assert_eq!(after.get_pixel(22, 13).0, [200, 10, 30]);
        assert!(after.enumerate_pixels().all(|(x, y, p)| x.abs_diff(20).max(y.abs_diff(15)) < 11 || p == before.get_pixel(x, y)));
    }

    #[test]
    fn see_through_pixels_become_the_backdrop() {
        let mut cut = RgbaImage::from_pixel(2, 1, image::Rgba([0, 0, 0, 0]));
        cut.put_pixel(1, 0, image::Rgba([9, 8, 7, 255]));
        let flat = opaque(&image::DynamicImage::ImageRgba8(cut));
        assert_eq!((flat.get_pixel(0, 0).0, flat.get_pixel(1, 0).0), ([BACKDROP_GREY; 3], [9, 8, 7]));
    }

    #[test]
    fn words_are_tidied() {
        assert!(prompt("  a red \n strap. ").starts_with("a red strap. Fill"));
    }
}
