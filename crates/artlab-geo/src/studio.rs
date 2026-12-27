//! Picture maths of the Image studio (docs/image-studio.md): marks drawn on a picture and the area they
//! point at, the bigger canvas of Extend, sizes the engine accepts, and keeping a picture's own pixels
//! outside the part that was meant to change.

use image::{GrayImage, Luma, Rgba, RgbaImage, imageops::FilterType};

/// sd.cpp takes sides that are a multiple of this.
pub const SIZE_STEP: u32 = 32;

/// `v` rounded to the nearest multiple of [`SIZE_STEP`] (at least one step).
pub fn snap(v: u32) -> u32 {
    ((v + SIZE_STEP / 2) / SIZE_STEP * SIZE_STEP).max(SIZE_STEP)
}

/// The size to draw a `w`×`h` picture at: the same shape with about `pixels` pixels, both sides
/// snapped. Edits draw at about the source's size, capped so a huge photo doesn't take 2K times.
pub fn working_size(w: u32, h: u32, pixels: u64) -> (u32, u32) {
    let area = w as f64 * h as f64;
    let k = if area > pixels as f64 { (pixels as f64 / area).sqrt() } else { 1.0 };
    (snap((w as f64 * k).round() as u32), snap((h as f64 * k).round() as u32))
}

/// Marks (anything not fully transparent in `marks`) over `picture`: the reference the model reads.
pub fn with_marks(picture: &RgbaImage, marks: &RgbaImage) -> RgbaImage {
    let marks = fit(marks, picture.width(), picture.height());
    let mut out = picture.clone();
    image::imageops::overlay(&mut out, &marks, 0, 0);
    out
}

fn fit(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    if img.dimensions() == (w, h) { img.clone() } else { image::imageops::resize(img, w, h, FilterType::Triangle) }
}

/// The area the marks point at: the marks themselves, everything they enclose (the inside of a
/// circle or a closed scribble) and a margin of `grow` pixels around both (an arrow's tip points just
/// past its end). White = may change.
pub fn marked_area(marks: &RgbaImage, grow: u32) -> GrayImage {
    let (w, h) = marks.dimensions();
    let ink = |x: u32, y: u32| marks.get_pixel(x, y).0[3] > 40;
    // Flood the paper from the border: what the flood can't reach is enclosed by ink.
    let mut outside = vec![false; (w * h) as usize];
    let mut stack: Vec<(u32, u32)> = Vec::new();
    for x in 0..w {
        stack.push((x, 0));
        stack.push((x, h - 1));
    }
    for y in 0..h {
        stack.push((0, y));
        stack.push((w - 1, y));
    }
    while let Some((x, y)) = stack.pop() {
        let i = (y * w + x) as usize;
        if outside[i] || ink(x, y) {
            continue;
        }
        outside[i] = true;
        if x > 0 {
            stack.push((x - 1, y));
        }
        if x + 1 < w {
            stack.push((x + 1, y));
        }
        if y > 0 {
            stack.push((x, y - 1));
        }
        if y + 1 < h {
            stack.push((x, y + 1));
        }
    }
    let area = GrayImage::from_fn(w, h, |x, y| Luma([if outside[(y * w + x) as usize] { 0 } else { 255 }]));
    grow_by(&area, grow)
}

/// White grown by `r` pixels (a square max filter, as separable passes).
pub fn grow_by(mask: &GrayImage, r: u32) -> GrayImage {
    if r == 0 {
        return mask.clone();
    }
    let (w, h) = mask.dimensions();
    let pass = |src: &GrayImage, horizontal: bool| {
        GrayImage::from_fn(w, h, |x, y| {
            let (lo, hi, at) =
                if horizontal { (x.saturating_sub(r), (x + r).min(w - 1), y) } else { (y.saturating_sub(r), (y + r).min(h - 1), x) };
            let m = (lo..=hi).map(|i| if horizontal { src.get_pixel(i, at).0[0] } else { src.get_pixel(at, i).0[0] }).max().unwrap_or(0);
            Luma([m])
        })
    };
    pass(&pass(mask, true), false)
}

/// How much is added on each side by Extend, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Margins {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl Margins {
    /// Margins that turn `w`×`h` into `tw`×`th` with the picture placed at `anchor` (0, 0.5 or 1 per
    /// axis: left/centre/right, top/middle/bottom). Never shrinks.
    pub fn to_size(w: u32, h: u32, tw: u32, th: u32, anchor: (f32, f32)) -> Self {
        let (ex, ey) = (tw.saturating_sub(w), th.saturating_sub(h));
        let left = (ex as f32 * anchor.0).round() as u32;
        let top = (ey as f32 * anchor.1).round() as u32;
        Self { left, top, right: ex - left, bottom: ey - top }
    }
}

/// Extend's bigger canvas: the picture over a blurred stretch of itself (so the new border starts
/// from its colours, not grey), and the mask of the new border, reaching `overlap` pixels into the
/// picture so the seam is redrawn too. The canvas is grown to the engine's size step (extra pixels go
/// to the right and bottom margins).
pub fn extend_canvas(picture: &RgbaImage, m: Margins, overlap: u32) -> (RgbaImage, GrayImage, Margins) {
    let (w, h) = picture.dimensions();
    let (tw, th) = (w + m.left + m.right, h + m.top + m.bottom);
    let (sw, sh) = (tw.div_ceil(SIZE_STEP) * SIZE_STEP, th.div_ceil(SIZE_STEP) * SIZE_STEP);
    let m = Margins { right: m.right + sw - tw, bottom: m.bottom + sh - th, ..m };
    let stretched = image::imageops::resize(picture, sw, sh, FilterType::Triangle);
    let mut canvas = image::imageops::blur(&stretched, (sw.max(sh) as f32 / 60.0).max(4.0));
    for p in canvas.pixels_mut() {
        p.0[3] = 255;
    }
    image::imageops::overlay(&mut canvas, picture, m.left as i64, m.top as i64);
    let inside = |x: u32, y: u32| {
        let (x0, y0) = (m.left + if m.left > 0 { overlap } else { 0 }, m.top + if m.top > 0 { overlap } else { 0 });
        let x1 = m.left + w - if m.right > 0 { overlap } else { 0 };
        let y1 = m.top + h - if m.bottom > 0 { overlap } else { 0 };
        x >= x0 && x < x1 && y >= y0 && y < y1
    };
    let mask = GrayImage::from_fn(sw, sh, |x, y| Luma([if inside(x, y) { 0 } else { 255 }]));
    (canvas, mask, m)
}

/// Soften a hard mask's edge by `px` pixels (inside stays full).
pub fn feather(mask: &GrayImage, px: f32) -> GrayImage {
    if px <= 0.0 {
        return mask.clone();
    }
    let blurred = image::imageops::blur(mask, px);
    GrayImage::from_fn(mask.width(), mask.height(), |x, y| Luma([mask.get_pixel(x, y).0[0].max(blurred.get_pixel(x, y).0[0])]))
}

/// `drawn` where `keep` is white, `original` elsewhere, blended by `keep`; both RGBA (a transparent
/// original keeps its alpha outside). `drawn` and `keep` are scaled to the original's size.
pub fn paste_into(original: &RgbaImage, drawn: &RgbaImage, keep: &GrayImage) -> RgbaImage {
    let (w, h) = original.dimensions();
    let drawn = fit(drawn, w, h);
    let keep = if keep.dimensions() != (w, h) { image::imageops::resize(keep, w, h, FilterType::Triangle) } else { keep.clone() };
    RgbaImage::from_fn(w, h, |x, y| {
        let a = keep.get_pixel(x, y).0[0] as f32 / 255.0;
        let (o, d) = (original.get_pixel(x, y).0, drawn.get_pixel(x, y).0);
        Rgba(std::array::from_fn(|k| (d[k] as f32 * a + o[k] as f32 * (1.0 - a)).round() as u8))
    })
}

/// A cut-out at the picture's own size. The cut-out engine (`trellis-cli --bg-only`) returns a square
/// around the subject (10 % margin, not scaled, colour premultiplied by alpha), which suits the 3D
/// steps; the Image studio keeps the whole picture. Its fully opaque pixels are the picture's own,
/// (give or take the truncation of colour × alpha), so where the square sat is found by them; the result is the picture's colour with the cut-out's
/// alpha (transparent outside the square). None when it can't be placed.
pub fn uncrop(picture: &RgbaImage, cut: &RgbaImage) -> Option<RgbaImage> {
    let (w, h) = (picture.width() as i64, picture.height() as i64);
    let (cw, ch) = (cut.width() as i64, cut.height() as i64);
    // Opaque pixels spread over the cut-out, as many as 96.
    let mut samples: Vec<(i64, i64, [u8; 3])> = Vec::new();
    let step = ((cw * ch) as f64 / 4096.0).sqrt().max(1.0) as i64;
    for y in (0..ch).step_by(step as usize) {
        for x in (0..cw).step_by(step as usize) {
            let p = cut.get_pixel(x as u32, y as u32);
            if p[3] == 255 {
                samples.push((x, y, [p[0], p[1], p[2]]));
            }
        }
    }
    if samples.len() < 8 {
        return None;
    }
    let pick = samples.len().div_ceil(96);
    let samples: Vec<_> = samples.into_iter().step_by(pick).collect();
    let fits = |ox: i64, oy: i64| {
        samples.iter().all(|&(x, y, rgb)| {
            let (px, py) = (ox + x, oy + y);
            px >= 0 && py >= 0 && px < w && py < h && {
                let q = picture.get_pixel(px as u32, py as u32);
                (0..3).all(|c| q[c].abs_diff(rgb[c]) <= 2)
            }
        })
    };
    let (ox, oy) = (-ch + 1..h).find_map(|oy| (-cw + 1..w).find(|&ox| fits(ox, oy)).map(|ox| (ox, oy)))?;
    let mut out = picture.clone();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let (cx, cy) = (x as i64 - ox, y as i64 - oy);
        let a = if cx >= 0 && cy >= 0 && cx < cw && cy < ch { cut.get_pixel(cx as u32, cy as u32)[3] } else { 0 };
        p[3] = ((p[3] as u16 * a as u16 + 127) / 255) as u8;
    }
    Some(out)
}

/// A cut-out cropped to its visible pixels with a margin of `pad` (a share of the larger side), or None
/// when nothing is visible.
pub fn crop_to_alpha(img: &RgbaImage, pad: f32) -> Option<RgbaImage> {
    let (w, h) = img.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > 8 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    if x1 < x0 {
        return None;
    }
    let m = ((x1 - x0).max(y1 - y0) as f32 * pad).round() as u32;
    let (x0, y0) = (x0.saturating_sub(m), y0.saturating_sub(m));
    let (x1, y1) = ((x1 + m).min(w - 1), (y1 + m).min(h - 1));
    Some(image::imageops::crop_imm(img, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image())
}

/// White where a cut-out is opaque (the subject), black where it is clear.
pub fn alpha_mask(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([if img.get_pixel(x, y)[3] > 127 { 255 } else { 0 }]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crops_to_what_is_visible() {
        let mut img = RgbaImage::new(100, 80);
        for y in 20..40 {
            for x in 30..50 {
                img.put_pixel(x, y, Rgba([1, 2, 3, 255]));
            }
        }
        let c = crop_to_alpha(&img, 0.1).unwrap();
        assert_eq!(c.dimensions(), (24, 24));
        assert!(crop_to_alpha(&RgbaImage::new(4, 4), 0.1).is_none());
        let m = alpha_mask(&img);
        assert_eq!((m.get_pixel(35, 25)[0], m.get_pixel(5, 5)[0]), (255, 0));
    }

    #[test]
    fn a_cropped_cut_out_goes_back_where_it_was() {
        // A busy picture, and a cut-out the way trellis-cli makes one: a square partly past the left edge.
        let pic = RgbaImage::from_fn(200, 150, |x, y| Rgba([(x * 7 + y * 3) as u8, (x * y) as u8, (y * 11) as u8, 255]));
        let (ox, oy, s) = (-10i64, 40i64, 90u32);
        let cut = RgbaImage::from_fn(s, s, |x, y| {
            let (px, py) = (ox + x as i64, oy + y as i64);
            let inside = (x as i64 - 45).pow(2) + (y as i64 - 45).pow(2) < 30 * 30;
            if px < 0 || !inside {
                return Rgba([0, 0, 0, 0]);
            }
            let p = pic.get_pixel(px as u32, py as u32);
            // BEN3 multiplies by an alpha just under 1 and truncates: one level darker.
            Rgba([p[0].saturating_sub(1), p[1].saturating_sub(1), p[2], 255])
        });
        let out = uncrop(&pic, &cut).expect("placed");
        assert_eq!(out.dimensions(), (200, 150));
        assert_eq!(out.get_pixel(35, 85)[3], 255, "the subject");
        assert_eq!(out.get_pixel(35, 85).0[..3], pic.get_pixel(35, 85).0[..3]);
        assert_eq!(out.get_pixel(150, 20)[3], 0, "outside the square");
        assert_eq!(out.get_pixel(5, 45)[3], 0, "inside the square, outside the subject");
    }

    #[test]
    fn sizes_snap_and_keep_their_shape() {
        assert_eq!(snap(1000), 992);
        assert_eq!(snap(1010), 1024);
        assert_eq!(snap(3), 32);
        assert_eq!(working_size(1024, 768, 1 << 20), (1024, 768));
        let (w, h) = working_size(4000, 3000, 1 << 20);
        assert!((w as f32 / h as f32 - 4.0 / 3.0).abs() < 0.03, "{w}×{h}");
        assert!((w * h) as u64 <= (1 << 20) + 40_000, "{w}×{h}");
    }

    #[test]
    fn a_circle_marks_its_inside_and_an_arrow_its_surroundings() {
        let mut marks = RgbaImage::new(64, 64);
        for t in 0..360 {
            let a = (t as f32).to_radians();
            let (x, y) = (20.0 + 10.0 * a.cos(), 20.0 + 10.0 * a.sin());
            marks.put_pixel(x.round() as u32, y.round() as u32, Rgba([255, 0, 0, 255]));
        }
        let area = marked_area(&marks, 0);
        assert_eq!(area.get_pixel(20, 20).0[0], 255, "the circle's inside");
        assert_eq!(area.get_pixel(50, 50).0[0], 0, "far outside");
        let mut arrow = RgbaImage::new(64, 64);
        for x in 5..40 {
            arrow.put_pixel(x, 30, Rgba([255, 0, 0, 255]));
        }
        let area = marked_area(&arrow, 6);
        assert_eq!(area.get_pixel(45, 30).0[0], 255, "just past the tip");
        assert_eq!(area.get_pixel(45, 45).0[0], 0);
    }

    #[test]
    fn extend_places_the_picture_and_masks_the_border() {
        let pic = RgbaImage::from_pixel(100, 64, Rgba([200, 10, 10, 255]));
        let m = Margins::to_size(100, 64, 160, 64, (0.5, 0.5));
        assert_eq!(m, Margins { left: 30, top: 0, right: 30, bottom: 0 });
        let (canvas, mask, m) = extend_canvas(&pic, m, 8);
        assert_eq!(canvas.dimensions(), (160, 64));
        assert_eq!(canvas.get_pixel(80, 32).0, [200, 10, 10, 255]);
        assert_eq!(mask.get_pixel(5, 32).0[0], 255, "the new border");
        assert_eq!(mask.get_pixel(34, 32).0[0], 255, "the overlap into the picture");
        assert_eq!(mask.get_pixel(80, 32).0[0], 0, "the picture itself");
        assert_eq!(mask.get_pixel(80, 0).0[0], 0, "no new rows, so the top edge stays");
        assert_eq!(m.left, 30);
        // Not a multiple of 32: the canvas grows to one, on the right.
        let (c, _, m) = extend_canvas(&pic, Margins { left: 10, ..Default::default() }, 0);
        assert_eq!(c.dimensions(), (128, 64));
        assert_eq!(m.right, 18);
    }

    #[test]
    fn paste_keeps_the_original_outside() {
        let orig = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 0]));
        let drawn = RgbaImage::from_pixel(8, 8, Rgba([255, 255, 255, 255]));
        let mut keep = GrayImage::new(8, 8);
        keep.put_pixel(2, 2, Luma([255]));
        let out = paste_into(&orig, &drawn, &keep);
        assert_eq!(out.get_pixel(2, 2).0, [255, 255, 255, 255]);
        assert_eq!(out.get_pixel(6, 6).0, [0, 0, 0, 0]);
        assert_eq!(grow_by(&keep, 1).get_pixel(3, 3).0[0], 255);
        assert_eq!(grow_by(&keep, 1).get_pixel(4, 4).0[0], 0);
    }
}
