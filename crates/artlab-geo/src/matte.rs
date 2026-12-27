//! Telling cut-outs from ordinary pictures (docs/images-for-3d.md#cut-out).

use image::{DynamicImage, GenericImageView, RgbaImage};

/// From this share of empty pixels on, a picture counts as cut out.
pub const EMPTY_SHARE: f64 = 0.02;
/// A pixel with less alpha than this is empty.
pub const EMPTY_ALPHA: u8 = 16;

/// Whether the background is already gone. That a file has an alpha channel means nothing: picture models write one that is
/// opaque everywhere, and with that the backdrop would be built in 3D.
pub fn is_cut_out(img: &DynamicImage) -> bool {
    if !img.color().has_alpha() {
        return false;
    }
    let (w, h) = img.dimensions();
    let empty = img.to_rgba8().pixels().filter(|p| p.0[3] < EMPTY_ALPHA).count();
    empty as f64 >= EMPTY_SHARE * w as f64 * h as f64 && empty > 0
}

/// The whole picture as its own cut-out, for a scene, a diorama or a subject the cut-out model gets wrong. Only the outermost
/// pixels are clear: Pixal3D refuses a picture without any transparency, and its subject's box is then the whole frame.
pub fn whole_picture(img: &DynamicImage) -> RgbaImage {
    let mut out = img.to_rgba8();
    let (w, h) = out.dimensions();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h;
        p.0[3] = if edge { 0 } else { 255 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn with_hole(size: u32, hole: u32) -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_fn(size, size, |x, y| Rgba([5, 6, 7, if x < hole && y < hole { 0 } else { 255 }])))
    }

    #[test]
    fn a_cut_out_is_told_by_what_is_empty() {
        assert!(is_cut_out(&with_hole(20, 10)));
        assert!(!is_cut_out(&with_hole(20, 0)), "an alpha channel that hides nothing");
        assert!(!is_cut_out(&with_hole(100, 5)), "a few stray pixels");
        assert!(!is_cut_out(&DynamicImage::new_rgb8(20, 20)));
    }

    #[test]
    fn the_whole_picture_is_kept_but_for_its_border() {
        let whole = whole_picture(&with_hole(12, 6));
        let clear = whole.pixels().filter(|p| p.0[3] == 0).count();
        assert_eq!(clear, 4 * 11);
        assert_eq!(whole.get_pixel(3, 3).0, [5, 6, 7, 255]);
    }
}
