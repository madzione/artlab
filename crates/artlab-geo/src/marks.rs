//! Marks drawn on a picture for Image › Edit (docs/image-studio.md, tool 02): circles, arrows, free pen lines
//! and text notes in red, green or blue. The studio keeps them as shapes (and saves them as
//! `picture-N.marks.json`); [`draw`] paints them into the transparent picture the pipeline lays over the
//! source before Qwen-Image reads it (`studio::with_marks`). Qwen-Image acts on "the red circle" and
//! leaves the marks out when the sentence asks it to (docs/image-studio.md#engine); [`names`] gives those words.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MarkColour {
    #[default]
    Red,
    Green,
    Blue,
}

impl MarkColour {
    pub const ALL: [Self; 3] = [Self::Red, Self::Green, Self::Blue];

    /// Strong, plain colours the model names without doubt (the mockup's).
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::Red => [255, 59, 59],
            Self::Green => [47, 208, 107],
            Self::Blue => [59, 130, 255],
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Green => "green",
            Self::Blue => "blue",
        }
    }
}

/// One mark, in the picture's own pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Shape {
    /// The ellipse inside the box from `a` to `b` (any two opposite corners).
    Circle { a: [f32; 2], b: [f32; 2] },
    /// From the tail `from` to the head `to`.
    Arrow { from: [f32; 2], to: [f32; 2] },
    /// A free line through the points.
    Pen { points: Vec<[f32; 2]> },
    /// A label with its top-left corner at `at`.
    Note { at: [f32; 2], text: String },
}

impl Shape {
    pub fn kind(&self) -> &'static str {
        match self {
            Shape::Circle { .. } => "circle",
            Shape::Arrow { .. } => "arrow",
            Shape::Pen { .. } => "line",
            Shape::Note { .. } => "note",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    pub colour: MarkColour,
    #[serde(flatten)]
    pub shape: Shape,
}

/// Line width for a picture of `w`×`h` (7 px at 1024², as thick as the spike's circle).
pub fn line_width(w: u32, h: u32) -> f32 {
    (w.max(h) as f32 * 0.007).max(3.0)
}

/// Note text height for a picture of `w`×`h` (24 px at 1024²: easy for the model to read).
pub fn note_size(w: u32, h: u32) -> f32 {
    (w.max(h) as f32 * 0.024).max(12.0)
}

/// An ellipse's outline as a closed run of points (the last equals the first).
pub fn ellipse_points(a: [f32; 2], b: [f32; 2], n: usize) -> Vec<[f32; 2]> {
    let (cx, cy) = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0);
    let (rx, ry) = ((a[0] - b[0]).abs() / 2.0, (a[1] - b[1]).abs() / 2.0);
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32 * std::f32::consts::TAU;
            [cx + rx * t.cos(), cy + ry * t.sin()]
        })
        .collect()
}

/// The arrow as line runs: the shaft and the two strokes of the head (each `head` long).
pub fn arrow_lines(from: [f32; 2], to: [f32; 2], head: f32) -> [[[f32; 2]; 2]; 3] {
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let len = (dx * dx + dy * dy).sqrt().max(1e-3);
    let (ux, uy) = (dx / len, dy / len);
    let head = head.min(len * 0.6);
    let side = |s: f32| {
        // 30° either side of the shaft, pointing back.
        let (c, sn) = (0.866_f32, 0.5_f32 * s);
        let (bx, by) = (-ux, -uy);
        [to[0] + head * (bx * c - by * sn), to[1] + head * (bx * sn + by * c)]
    };
    [[from, to], [to, side(1.0)], [to, side(-1.0)]]
}

/// The box a note takes in the picture: text size `px`, padding a third of it.
pub fn note_box(font: &[u8], text: &str, at: [f32; 2], px: f32) -> ([f32; 2], [f32; 2]) {
    let w = FontRef::try_from_slice(font).map(|f| text_width(&f, text, px)).unwrap_or(text.chars().count() as f32 * px * 0.55);
    let pad = px / 3.0;
    (at, [at[0] + w + 2.0 * pad, at[1] + px * 1.2 + 2.0 * pad])
}

fn text_width(font: &FontRef, text: &str, px: f32) -> f32 {
    let f = font.as_scaled(PxScale::from(px));
    let mut w = 0.0;
    let mut last = None;
    for c in text.chars() {
        let id = f.glyph_id(c);
        if let Some(l) = last {
            w += f.kern(l, id);
        }
        w += f.h_advance(id);
        last = Some(id);
    }
    w
}

/// The marks painted on a transparent `w`×`h` picture (anti-aliased). `font` draws the notes.
pub fn draw(w: u32, h: u32, marks: &[Mark], font: &[u8]) -> RgbaImage {
    let mut out = RgbaImage::new(w, h);
    let lw = line_width(w, h);
    for m in marks {
        let rgb = m.colour.rgb();
        match &m.shape {
            Shape::Circle { a, b } => polyline(&mut out, &ellipse_points(*a, *b, 96), lw, rgb),
            Shape::Arrow { from, to } => {
                for seg in arrow_lines(*from, *to, lw * 5.0) {
                    polyline(&mut out, &seg, lw, rgb);
                }
            }
            Shape::Pen { points } => polyline(&mut out, points, lw, rgb),
            Shape::Note { at, text } => note(&mut out, font, text, *at, note_size(w, h), rgb),
        }
    }
    out
}

/// Words for the marks, for the sentence that asks the model to leave them out:
/// "red circle", "red arrow", "blue note", in drawing order, each kind and colour once.
pub fn names(marks: &[Mark]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for m in marks {
        let n = format!("{} {}", m.colour.word(), m.shape.kind());
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// "Remove the red circle, the red arrow and the blue note." (docs/image-studio.md#engine: the spike's wording).
pub fn removal_sentence(names: &[String]) -> String {
    let the: Vec<String> = names.iter().map(|n| format!("the {n}")).collect();
    match the.len() {
        0 => "Remove the marks drawn on the picture.".to_string(),
        1 => format!("Remove {}.", the[0]),
        n => format!("Remove {} and {} drawn on the picture.", the[..n - 1].join(", "), the[n - 1]),
    }
}

/// Blend `rgb` at coverage `c` (0..1) into a pixel, keeping the strongest coverage.
fn put(img: &mut RgbaImage, x: i64, y: i64, rgb: [u8; 3], c: f32) {
    if x < 0 || y < 0 || x >= img.width() as i64 || y >= img.height() as i64 || c <= 0.0 {
        return;
    }
    let a = (c.min(1.0) * 255.0).round() as u8;
    let p = img.get_pixel_mut(x as u32, y as u32);
    if a >= p.0[3] {
        *p = Rgba([rgb[0], rgb[1], rgb[2], a]);
    }
}

/// A round-capped line of width `lw` through `pts`.
fn polyline(img: &mut RgbaImage, pts: &[[f32; 2]], lw: f32, rgb: [u8; 3]) {
    let r = lw / 2.0;
    if pts.len() == 1 {
        return polyline(img, &[pts[0], pts[0]], lw, rgb);
    }
    for s in pts.windows(2) {
        let (a, b) = (s[0], s[1]);
        let (x0, x1) = ((a[0].min(b[0]) - r - 1.0).floor() as i64, (a[0].max(b[0]) + r + 1.0).ceil() as i64);
        let (y0, y1) = ((a[1].min(b[1]) - r - 1.0).floor() as i64, (a[1].max(b[1]) + r + 1.0).ceil() as i64);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        for y in y0.max(0)..=y1.min(img.height() as i64 - 1) {
            for x in x0.max(0)..=x1.min(img.width() as i64 - 1) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let t = (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0);
                let (qx, qy) = (a[0] + t * dx - px, a[1] + t * dy - py);
                let d = (qx * qx + qy * qy).sqrt();
                put(img, x, y, rgb, r + 0.5 - d);
            }
        }
    }
}

/// A filled label in `rgb` with the text in white.
fn note(img: &mut RgbaImage, font: &[u8], text: &str, at: [f32; 2], px: f32, rgb: [u8; 3]) {
    if text.trim().is_empty() {
        return;
    }
    let (min, max) = note_box(font, text, at, px);
    let rad = px / 4.0;
    for y in min[1].floor() as i64..=max[1].ceil() as i64 {
        for x in min[0].floor() as i64..=max[0].ceil() as i64 {
            // Rounded corners by the distance to the inner box.
            let (px_, py_) = (x as f32 + 0.5, y as f32 + 0.5);
            let qx = (min[0] + rad - px_).max(px_ - (max[0] - rad)).max(0.0);
            let qy = (min[1] + rad - py_).max(py_ - (max[1] - rad)).max(0.0);
            put(img, x, y, rgb, rad + 0.5 - (qx * qx + qy * qy).sqrt());
        }
    }
    let Ok(f) = FontRef::try_from_slice(font) else { return };
    let scaled = f.as_scaled(PxScale::from(px));
    let pad = px / 3.0;
    let mut x = at[0] + pad;
    let base = at[1] + pad + (px * 1.2 - (scaled.ascent() - scaled.descent())) / 2.0 + scaled.ascent();
    let mut last = None;
    for c in text.chars() {
        let id = scaled.glyph_id(c);
        if let Some(l) = last {
            x += scaled.kern(l, id);
        }
        let g = id.with_scale_and_position(PxScale::from(px), point(x, base));
        x += scaled.h_advance(id);
        last = Some(id);
        let Some(o) = f.outline_glyph(g) else { continue };
        let bb = o.px_bounds();
        o.draw(|gx, gy, c| {
            let (ix, iy) = (bb.min.x as i64 + gx as i64, bb.min.y as i64 + gy as i64);
            if ix < 0 || iy < 0 || ix >= img.width() as i64 || iy >= img.height() as i64 || c <= 0.0 {
                return;
            }
            let p = img.get_pixel_mut(ix as u32, iy as u32);
            let k = c.min(1.0);
            for ch in 0..3 {
                p.0[ch] = (p.0[ch] as f32 * (1.0 - k) + 255.0 * k).round() as u8;
            }
            p.0[3] = 255;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FONT: &[u8] = include_bytes!("../../artlab-app/assets/fonts/FiraSans-Medium.ttf");

    #[test]
    fn draws_each_kind_where_it_belongs() {
        let marks = vec![
            Mark { colour: MarkColour::Red, shape: Shape::Circle { a: [100.0, 100.0], b: [300.0, 200.0] } },
            Mark { colour: MarkColour::Blue, shape: Shape::Arrow { from: [600.0, 600.0], to: [450.0, 450.0] } },
            Mark { colour: MarkColour::Green, shape: Shape::Pen { points: vec![[50.0, 900.0], [200.0, 950.0], [300.0, 900.0]] } },
            Mark { colour: MarkColour::Red, shape: Shape::Note { at: [700.0, 100.0], text: "gold".into() } },
        ];
        let img = draw(1024, 1024, &marks, FONT);
        // The circle's outline at its right end, nothing in its middle.
        assert_eq!(img.get_pixel(300, 150).0, [255, 59, 59, 255]);
        assert_eq!(img.get_pixel(200, 150).0[3], 0);
        // The arrow's shaft and head.
        assert_eq!(img.get_pixel(525, 525).0[..3], [59, 130, 255]);
        assert!(img.get_pixel(452, 452).0[3] > 200);
        // The pen line.
        assert!(img.get_pixel(200, 950).0[3] > 200);
        // The note: a red label with white letters inside it.
        let (min, max) = note_box(FONT, "gold", [700.0, 100.0], note_size(1024, 1024));
        assert_eq!(img.get_pixel(min[0] as u32 + 2, (min[1] + max[1]) as u32 / 2).0, [255, 59, 59, 255]);
        let white = (min[0] as u32..max[0] as u32)
            .flat_map(|x| (min[1] as u32..max[1] as u32).map(move |y| (x, y)))
            .filter(|&(x, y)| img.get_pixel(x, y).0 == [255, 255, 255, 255])
            .count();
        assert!(white > 50, "{white} white pixels");
        // What the marks enclose is the area that may change.
        let area = crate::studio::marked_area(&img, 0);
        assert_eq!(area.get_pixel(200, 150).0[0], 255);
        assert_eq!(area.get_pixel(900, 900).0[0], 0);
    }

    #[test]
    fn names_and_removal() {
        let m = |c, shape| Mark { colour: c, shape };
        let marks = vec![
            m(MarkColour::Red, Shape::Circle { a: [0.0, 0.0], b: [1.0, 1.0] }),
            m(MarkColour::Red, Shape::Circle { a: [5.0, 5.0], b: [9.0, 9.0] }),
            m(MarkColour::Blue, Shape::Arrow { from: [0.0, 0.0], to: [1.0, 1.0] }),
            m(MarkColour::Green, Shape::Note { at: [0.0, 0.0], text: "x".into() }),
        ];
        let n = names(&marks);
        assert_eq!(n, ["red circle", "blue arrow", "green note"]);
        assert_eq!(removal_sentence(&n), "Remove the red circle, the blue arrow and the green note drawn on the picture.");
        assert_eq!(removal_sentence(&n[..1]), "Remove the red circle.");
        assert_eq!(removal_sentence(&[]), "Remove the marks drawn on the picture.");
        let json = serde_json::to_string(&marks[2]).unwrap();
        assert_eq!(json, r#"{"colour":"blue","kind":"arrow","from":[0.0,0.0],"to":[1.0,1.0]}"#);
        assert_eq!(serde_json::from_str::<Mark>(&json).unwrap(), marks[2]);
    }
}
