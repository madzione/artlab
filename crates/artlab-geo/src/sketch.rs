//! Sketch strokes and rendering for Image › Generate (docs/image-studio.md): freehand pen, straight
//! lines, boxes, ellipses and eraser over white paper or an optional base picture. Coordinates are
//! normalized to `[0, 1] × [0, 1]` so changing the output resolution (Draft 1 MP ↔ Full 2K) keeps
//! strokes sharp, and [`SketchDoc`] serializes cleanly beside generated pictures (`picture-N.sketch.json`).

use std::path::PathBuf;

use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

/// Pure white paper: Qwen-Image 2.1 recognizes dark or coloured strokes on white paper as a sketch.
pub const PAPER: [u8; 3] = [255, 255, 255];

/// Default ink (near-black) and curated sketch colours for line work and colour blocking.
pub const PALETTE: [(&str, [u8; 3]); 10] = [
    ("Black", [24, 24, 28]),
    ("Grey", [132, 136, 148]),
    ("Brown", [138, 86, 52]),
    ("Red", [224, 56, 56]),
    ("Orange", [238, 134, 42]),
    ("Yellow", [238, 200, 48]),
    ("Green", [48, 168, 86]),
    ("Blue", [48, 122, 232]),
    ("Purple", [146, 78, 214]),
    ("White", PAPER),
];

/// Default stroke width as a fraction of the canvas's shorter side (~8 px at 1024²).
pub const DEFAULT_WIDTH: f32 = 0.008;

/// Stroke width bounds (fraction of the shorter side).
pub const MIN_WIDTH: f32 = 0.003;
pub const MAX_WIDTH: f32 = 0.08;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SketchTool {
    #[default]
    Pen,
    Line,
    Box,
    Circle,
    Eraser,
}

/// One geometric primitive in normalized `[0, 1] × [0, 1]` canvas coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum SketchShape {
    Pen { points: Vec<[f32; 2]> },
    Line { from: [f32; 2], to: [f32; 2] },
    Box { a: [f32; 2], b: [f32; 2] },
    Circle { a: [f32; 2], b: [f32; 2] },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    pub colour: [u8; 3],
    /// Width as a fraction of the canvas's shorter side.
    pub width: f32,
    #[serde(default)]
    pub filled: bool,
    #[serde(flatten)]
    pub shape: SketchShape,
}

/// Serializable sketch state stored beside a generated version (`picture-N.sketch.json`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SketchDoc {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<PathBuf>,
    #[serde(default)]
    pub strokes: Vec<Stroke>,
}

/// Closed rectangle outline from two opposite corners `a` and `b`.
pub fn rect_points(a: [f32; 2], b: [f32; 2]) -> [[f32; 2]; 5] {
    let (x0, x1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (y0, y1) = (a[1].min(b[1]), a[1].max(b[1]));
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

/// Closed ellipse outline inside the box `a..b`.
pub fn ellipse_points(a: [f32; 2], b: [f32; 2], n: usize) -> Vec<[f32; 2]> {
    crate::marks::ellipse_points(a, b, n)
}

/// Composite an RGBA image over white paper (transparent line-art PNGs become dark lines on white).
pub fn on_paper(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::from_pixel(w, h, Rgba([PAPER[0], PAPER[1], PAPER[2], 255]));
    for (dst, src) in out.pixels_mut().zip(img.pixels()) {
        let a = src.0[3] as f32 / 255.0;
        if a <= 0.0 {
            continue;
        }
        if src.0[3] == 255 {
            *dst = *src;
        } else {
            for (d, (&s, &p)) in dst.0[..3].iter_mut().zip(src.0[..3].iter().zip(&PAPER)) {
                *d = (p as f32 * (1.0 - a) + s as f32 * a).round() as u8;
            }
        }
    }
    out
}

/// Soften a sketch on white paper so a reference-guided diffusion model reads broad massing and
/// colour placement instead of tracing crisp strokes. `sigma_frac` is the Gaussian radius as a
/// fraction of the shorter side; `boost` (< 1.0, e.g. 0.65) deepens faint blurred thin lines
/// while keeping white paper pure white.
pub fn soften(img: &RgbaImage, sigma_frac: f32, boost: f32) -> RgbaImage {
    let short = img.width().min(img.height()) as f32;
    let sigma = short * sigma_frac;
    if sigma <= 0.25 || img.width() == 0 || img.height() == 0 {
        return img.clone();
    }
    let mut out = imageops::fast_blur(img, sigma);
    if (boost - 1.0).abs() > 1e-3 {
        let mut lut = [0u8; 256];
        for (v, slot) in lut.iter_mut().enumerate() {
            let ink = (1.0 - v as f32 / 255.0).clamp(0.0, 1.0);
            *slot = ((1.0 - ink.powf(boost)) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        for p in out.pixels_mut() {
            p.0[0] = lut[p.0[0] as usize];
            p.0[1] = lut[p.0[1] as usize];
            p.0[2] = lut[p.0[2] as usize];
            p.0[3] = 255;
        }
    }
    out
}

/// Render a sketch of `w`×`h` pixels: white paper, optional aspect-fitted `base` picture, then `strokes`.
pub fn render(w: u32, h: u32, base: Option<&RgbaImage>, strokes: &[Stroke]) -> RgbaImage {
    if w == 0 || h == 0 {
        return RgbaImage::new(0, 0);
    }
    let mut out = RgbaImage::from_pixel(w, h, Rgba([PAPER[0], PAPER[1], PAPER[2], 255]));
    if let Some(img) = base
        && img.width() > 0
        && img.height() > 0
    {
        let scale = (w as f64 / img.width() as f64).min(h as f64 / img.height() as f64);
        let fw = ((img.width() as f64 * scale).round() as u32).clamp(1, w);
        let fh = ((img.height() as f64 * scale).round() as u32).clamp(1, h);
        let flat = on_paper(img);
        let fitted = if (fw, fh) == flat.dimensions() { flat } else { imageops::resize(&flat, fw, fh, imageops::FilterType::Lanczos3) };
        let ox = (w - fw) / 2;
        let oy = (h - fh) / 2;
        for y in 0..fh {
            for x in 0..fw {
                *out.get_pixel_mut(ox + x, oy + y) = *fitted.get_pixel(x, y);
            }
        }
    }
    let short = w.min(h) as f32;
    let to_px = |p: [f32; 2]| [p[0] * w as f32, p[1] * h as f32];
    for s in strokes {
        let lw = (s.width.clamp(MIN_WIDTH, MAX_WIDTH) * short).max(1.5);
        match &s.shape {
            SketchShape::Pen { points } if !points.is_empty() => {
                let pts: Vec<[f32; 2]> = points.iter().copied().map(to_px).collect();
                polyline(&mut out, &pts, lw, s.colour);
            }
            SketchShape::Pen { .. } => {}
            SketchShape::Line { from, to } => {
                polyline(&mut out, &[to_px(*from), to_px(*to)], lw, s.colour);
            }
            SketchShape::Box { a, b } => {
                let (pa, pb) = (to_px(*a), to_px(*b));
                if s.filled {
                    fill_rect(&mut out, pa, pb, s.colour);
                } else {
                    polyline(&mut out, &rect_points(pa, pb), lw, s.colour);
                }
            }
            SketchShape::Circle { a, b } => {
                let (pa, pb) = (to_px(*a), to_px(*b));
                if s.filled {
                    fill_ellipse(&mut out, pa, pb, s.colour);
                } else {
                    polyline(&mut out, &ellipse_points(pa, pb, 96), lw, s.colour);
                }
            }
        }
    }
    out
}

/// Alpha-blend `rgb` at coverage `c` (0..1) into an opaque pixel.
fn blend(img: &mut RgbaImage, x: i64, y: i64, rgb: [u8; 3], c: f32) {
    if x < 0 || y < 0 || x >= img.width() as i64 || y >= img.height() as i64 || c <= 0.0 {
        return;
    }
    let a = c.min(1.0);
    let p = img.get_pixel_mut(x as u32, y as u32);
    for (d, &s) in p.0[..3].iter_mut().zip(&rgb) {
        *d = (*d as f32 * (1.0 - a) + s as f32 * a).round() as u8;
    }
    p.0[3] = 255;
}

/// Round-capped anti-aliased polyline. Tracks per-pixel maximum coverage within one stroke so
/// overlapping caps at vertices don't double-blend translucent edge fringes.
fn polyline(img: &mut RgbaImage, pts: &[[f32; 2]], lw: f32, rgb: [u8; 3]) {
    if pts.is_empty() {
        return;
    }
    let r = lw / 2.0;
    let segs: Vec<([f32; 2], [f32; 2])> =
        if pts.len() == 1 { vec![(pts[0], pts[0])] } else { pts.windows(2).map(|w| (w[0], w[1])).collect() };
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(a, b) in &segs {
        min_x = min_x.min(a[0]).min(b[0]);
        max_x = max_x.max(a[0]).max(b[0]);
        min_y = min_y.min(a[1]).min(b[1]);
        max_y = max_y.max(a[1]).max(b[1]);
    }
    let x0 = ((min_x - r - 1.0).floor() as i64).max(0);
    let x1 = ((max_x + r + 1.0).ceil() as i64).min(img.width() as i64 - 1);
    let y0 = ((min_y - r - 1.0).floor() as i64).max(0);
    let y1 = ((max_y + r + 1.0).ceil() as i64).min(img.height() as i64 - 1);
    if x0 > x1 || y0 > y1 {
        return;
    }
    let bw = (x1 - x0 + 1) as usize;
    let bh = (y1 - y0 + 1) as usize;
    let mut cov = vec![0.0_f32; bw * bh];
    for &(a, b) in &segs {
        let sx0 = ((a[0].min(b[0]) - r - 1.0).floor() as i64).max(x0);
        let sx1 = ((a[0].max(b[0]) + r + 1.0).ceil() as i64).min(x1);
        let sy0 = ((a[1].min(b[1]) - r - 1.0).floor() as i64).max(y0);
        let sy1 = ((a[1].max(b[1]) + r + 1.0).ceil() as i64).min(y1);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        for y in sy0..=sy1 {
            let row = (y - y0) as usize * bw;
            let py = y as f32 + 0.5;
            for x in sx0..=sx1 {
                let px = x as f32 + 0.5;
                let t = (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0);
                let (qx, qy) = (a[0] + t * dx - px, a[1] + t * dy - py);
                let c = (r + 0.5 - (qx * qx + qy * qy).sqrt()).clamp(0.0, 1.0);
                let idx = row + (x - x0) as usize;
                if c > cov[idx] {
                    cov[idx] = c;
                }
            }
        }
    }
    for dy in 0..bh {
        let row = dy * bw;
        let y = y0 + dy as i64;
        for dx in 0..bw {
            let c = cov[row + dx];
            if c > 0.0 {
                blend(img, x0 + dx as i64, y, rgb, c);
            }
        }
    }
}

fn fill_rect(img: &mut RgbaImage, a: [f32; 2], b: [f32; 2], rgb: [u8; 3]) {
    let (fx0, fx1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (fy0, fy1) = (a[1].min(b[1]), a[1].max(b[1]));
    let x0 = (fx0.floor() as i64).max(0);
    let x1 = (fx1.ceil() as i64).min(img.width() as i64 - 1);
    let y0 = (fy0.floor() as i64).max(0);
    let y1 = (fy1.ceil() as i64).min(img.height() as i64 - 1);
    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        let cy = (py - fy0 + 0.5).min(fy1 - py + 0.5).clamp(0.0, 1.0);
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let cx = (px - fx0 + 0.5).min(fx1 - px + 0.5).clamp(0.0, 1.0);
            blend(img, x, y, rgb, cx * cy);
        }
    }
}

fn fill_ellipse(img: &mut RgbaImage, a: [f32; 2], b: [f32; 2], rgb: [u8; 3]) {
    let (cx, cy) = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0);
    let (rx, ry) = ((a[0] - b[0]).abs() / 2.0, (a[1] - b[1]).abs() / 2.0);
    if rx < 0.5 || ry < 0.5 {
        return;
    }
    let x0 = ((cx - rx - 1.0).floor() as i64).max(0);
    let x1 = ((cx + rx + 1.0).ceil() as i64).min(img.width() as i64 - 1);
    let y0 = ((cy - ry - 1.0).floor() as i64).max(0);
    let y1 = ((cy + ry + 1.0).ceil() as i64).min(img.height() as i64 - 1);
    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        let ny = (py - cy) / ry;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let nx = (px - cx) / rx;
            let d = (nx * nx + ny * ny).sqrt();
            // Approximate pixel-space signed distance from the ellipse boundary for clean AA.
            let grad = ((nx / rx).hypot(ny / ry)).max(1e-6);
            let px_dist = (d - 1.0) / grad;
            blend(img, x, y, rgb, (0.5 - px_dist).clamp(0.0, 1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_shapes_eraser_and_transparent_base_on_paper() {
        let mut base = RgbaImage::new(100, 100);
        // Transparent background with an opaque red block in the middle.
        for y in 45..55 {
            for x in 45..55 {
                base.put_pixel(x, y, Rgba([200, 10, 10, 255]));
            }
        }
        let strokes = vec![
            Stroke { colour: [24, 24, 28], width: 0.02, filled: false, shape: SketchShape::Line { from: [0.1, 0.2], to: [0.9, 0.2] } },
            Stroke { colour: [48, 122, 232], width: 0.01, filled: true, shape: SketchShape::Box { a: [0.1, 0.6], b: [0.4, 0.9] } },
            Stroke { colour: [48, 168, 86], width: 0.01, filled: true, shape: SketchShape::Circle { a: [0.6, 0.6], b: [0.9, 0.9] } },
            // Eraser stroke over the middle of the top line.
            Stroke { colour: PAPER, width: 0.04, filled: false, shape: SketchShape::Pen { points: vec![[0.5, 0.15], [0.5, 0.25]] } },
        ];
        let img = render(200, 200, Some(&base), &strokes);
        assert_eq!(img.get_pixel(0, 0).0, [255, 255, 255, 255], "transparent base becomes white paper");
        assert_eq!(img.get_pixel(100, 100).0[0], 200, "opaque base pixel survives");
        assert_eq!(img.get_pixel(40, 40).0[..3], [24, 24, 28], "line drawn");
        assert_eq!(img.get_pixel(100, 40).0[..3], PAPER, "eraser clears line back to paper");
        assert_eq!(img.get_pixel(50, 150).0[..3], [48, 122, 232], "filled box");
        assert_eq!(img.get_pixel(150, 150).0[..3], [48, 168, 86], "filled circle");
    }

    #[test]
    fn sketch_doc_round_trips_json() {
        let doc = SketchDoc {
            base: Some(PathBuf::from("base.png")),
            strokes: vec![Stroke {
                colour: [224, 56, 56],
                width: 0.01,
                filled: true,
                shape: SketchShape::Circle { a: [0.2, 0.2], b: [0.8, 0.8] },
            }],
        };
        let j = serde_json::to_string(&doc).unwrap();
        assert_eq!(serde_json::from_str::<SketchDoc>(&j).unwrap(), doc);
    }

    #[test]
    fn soften_blurs_strokes_while_keeping_paper_white() {
        let strokes = vec![Stroke {
            colour: [24, 24, 28],
            width: 0.01,
            filled: false,
            shape: SketchShape::Line { from: [0.2, 0.5], to: [0.8, 0.5] },
        }];
        let crisp = render(200, 200, None, &strokes);
        let soft = soften(&crisp, 0.015, 0.65);
        assert_eq!(soft.get_pixel(0, 0).0, [255, 255, 255, 255], "paper stays pure white");
        // Pixels just off the stroke edge become darkened (soft halo), while stroke peak stays clearly visible.
        assert!(soft.get_pixel(100, 100).0[0] < 180, "stroke stays visible after softening");
        assert!(soft.get_pixel(100, 104).0[0] < 250, "stroke spreads softly beyond crisp edge");
    }

    #[test]
    fn zero_size_renders_safely() {
        assert_eq!(render(0, 10, None, &[]).dimensions(), (0, 0));
        assert_eq!(render(10, 0, None, &[]).dimensions(), (0, 0));
    }
}
