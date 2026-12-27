//! Lays a picture exactly onto the model before Pixel Match paints from it (docs/images-for-3d.md#pixel-match).
//!
//! A model never sits quite where its picture shows it. As a whole it is a little off in size and place; that is read from the two
//! outlines. And the image model built an eye or a buckle some pixels away from where it is drawn; that is read from small patches
//! that look alike. Both only correct: outlines that don't match, patches without a clear best place and moves of more than a few
//! pixels are left alone. Dense optical flow was tried and made things up on cloth and skin.
//!
//! Distances in pixels are for a picture of 768 pixels and grow with it.

use glam::DVec3;
use image::{Rgba, RgbaImage};
use rayon::prelude::*;

use crate::pixel_match::{NONE, PaintMesh, View, sample, view_raster};

pub const REFERENCE_WIDTH: f64 = 768.0;
/// Nothing is moved further than this.
pub const MAX_SHIFT_PX: f64 = 6.0;
/// Outlines that share less than this of their area show different things.
pub const MIN_OUTLINE_IOU: f64 = 0.8;
const SCALES: std::ops::RangeInclusive<i32> = -6..=6;
const SCALE_STEP: f64 = 0.005;

/// What was done to one picture.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub struct AlignReport {
    pub scale: f64,
    pub dx: i32,
    pub dy: i32,
    /// Shared area of the outlines (1: the same) before and after.
    pub iou_before: f64,
    pub iou_after: f64,
    /// Patches found again elsewhere in the picture.
    pub matches: usize,
}

/// The model in its own paint, seen by a view's camera: where it is, and its colours there.
pub fn own_colours(view: &View, mesh: &PaintMesh, view_pos: &[DVec3], texture: &RgbaImage) -> (Vec<bool>, Vec<[u8; 3]>) {
    let r = view_raster(view, view_pos, mesh.triangles);
    let (tw, th) = (texture.width() as f64, texture.height() as f64);
    r.face
        .par_iter()
        .zip(&r.bary)
        .map(|(&f, b)| {
            if f == NONE {
                return (false, [0; 3]);
            }
            let uv = mesh.triangles[f as usize].map(|i| mesh.uvs[i as usize]);
            let at = |k: usize| (0..3).map(|c| uv[c][k] as f64 * b[c] as f64).sum::<f64>();
            let c = sample(texture, at(0) * tw, at(1) * th);
            (true, [c[0], c[1], c[2]].map(|v| v.round() as u8))
        })
        .unzip()
}

/// A shape as the stretches it covers in each row.
struct Outline {
    rows: Vec<Vec<(f64, f64)>>,
}

impl Outline {
    fn new(mask: &[bool], width: u32) -> Self {
        let rows = mask
            .chunks(width as usize)
            .map(|row| {
                let mut out = vec![];
                let mut x = 0;
                for run in row.chunk_by(|a, b| a == b) {
                    if run[0] {
                        out.push((x as f64, (x + run.len()) as f64));
                    }
                    x += run.len();
                }
                out
            })
            .collect();
        Outline { rows }
    }

    fn area(&self) -> f64 {
        self.rows.iter().flatten().map(|(a, b)| b - a).sum()
    }

    /// Middle of the box around it.
    fn centre(&self) -> Option<[f64; 2]> {
        let filled = |y: &usize| !self.rows[*y].is_empty();
        let (top, bottom) = ((0..self.rows.len()).find(filled)?, (0..self.rows.len()).rev().find(filled)?);
        let (lo, hi) = self.rows.iter().flatten().fold((f64::MAX, f64::MIN), |(lo, hi), r| (lo.min(r.0), hi.max(r.1)));
        Some([(lo + hi) / 2.0, (top + bottom + 1) as f64 / 2.0])
    }

    /// Shared area over joint area with `other`, when a point p of this one lies on `f.apply(p)` of the other.
    fn iou(&self, other: &Outline, f: &Fit) -> f64 {
        let (mut shared, mut theirs) = (0.0, 0.0);
        for (y, row) in self.rows.iter().enumerate() {
            let there = f.apply([0.0, y as f64 + 0.5])[1].floor();
            if there < 0.0 || there as usize >= other.rows.len() {
                continue;
            }
            for &(a, b) in &other.rows[there as usize] {
                let (a, b) = (f.back(a), f.back(b));
                theirs += b - a;
                shared += row.iter().map(|r| (b.min(r.1) - a.max(r.0)).max(0.0)).sum::<f64>();
            }
        }
        shared / (self.area() + theirs - shared).max(1.0)
    }
}

/// Where the picture shows what the model has at a point: scaled about the model's middle, then moved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub scale: f64,
    pub shift: [i32; 2],
    pub centre: [f64; 2],
    pub iou_before: f64,
    pub iou_after: f64,
}

impl Fit {
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|k| (p[k] - self.centre[k]) * self.scale + self.centre[k] + self.shift[k] as f64)
    }
    /// The x that [`Fit::apply`] takes to `x`.
    fn back(&self, x: f64) -> f64 {
        (x - self.shift[0] as f64 - self.centre[0]) / self.scale + self.centre[0]
    }
}

/// The scale (0.97 to 1.03) and shift that lay a picture's outline onto the model's.
pub fn fit_outlines(model: &[bool], picture: &[bool], width: u32, max_shift: i32) -> Fit {
    let (model, picture) = (Outline::new(model, width), Outline::new(picture, width));
    let mut same = Fit { scale: 1.0, shift: [0, 0], centre: model.centre().unwrap_or_default(), iou_before: 0.0, iou_after: 0.0 };
    same.iou_before = model.iou(&picture, &same);
    same.iou_after = same.iou_before;
    if same.iou_before < MIN_OUTLINE_IOU {
        return same;
    }
    let tries: Vec<Fit> = SCALES
        .flat_map(|s| (-max_shift..=max_shift).flat_map(move |dx| (-max_shift..=max_shift).map(move |dy| (s, dx, dy))))
        .map(|(s, dx, dy)| Fit { scale: 1.0 + s as f64 * SCALE_STEP, shift: [dx, dy], ..same })
        .collect();
    // Between fits that are as good as each other, the one that changes least.
    let effort = |f: &Fit| 1e-5 * ((f.scale - 1.0).abs() / SCALE_STEP + (f.shift[0] as f64).hypot(f.shift[1] as f64));
    tries
        .into_par_iter()
        .map(|f| Fit { iou_after: model.iou(&picture, &f), ..f })
        .max_by(|a, b| (a.iou_after - effort(a)).total_cmp(&(b.iou_after - effort(b))))
        .filter(|f| f.iou_after > same.iou_before)
        .unwrap_or(same)
}

/// A soft blur of `sigma` pixels; beyond its edges the image goes on as it ends.
pub fn gaussian(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 || src.is_empty() {
        return src.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let bell: Vec<f64> = (-r..=r).map(|d| (-0.5 * (d as f64 / sigma).powi(2)).exp()).collect();
    let all: f64 = bell.iter().sum();
    let bell: Vec<f32> = bell.iter().map(|k| (k / all) as f32).collect();
    let mut along = vec![0.0f32; src.len()];
    along.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, row)| {
        for (x, o) in out.iter_mut().enumerate() {
            *o = bell.iter().enumerate().map(|(k, b)| b * row[(x as isize + k as isize - r).clamp(0, w as isize - 1) as usize]).sum();
        }
    });
    let mut out = vec![0.0f32; src.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for (k, b) in bell.iter().enumerate() {
            let from = (y as isize + k as isize - r).clamp(0, h as isize - 1) as usize;
            out.iter_mut().zip(&along[from * w..(from + 1) * w]).for_each(|(o, v)| *o += b * v);
        }
    });
    out
}

/// Samples to each side of a patch's middle.
const PATCH: i32 = 12;
/// A patch whose greys vary less than this has nothing to recognise.
const MIN_CONTRAST: f32 = 6.0;
/// How alike two patches have to be (correlation, 1: the same), and by how much more than anywhere else.
const MIN_LIKENESS: f32 = 0.7;
const MIN_LEAD: f32 = 0.04;

fn grey(c: &[u8; 3]) -> f32 {
    0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32
}

/// How to move each pixel so that `picture` shows there what `own` does (`own(p)` looks like `picture(p + move)`), and how many
/// patches that rests on. Only patches wholly within `mask` are compared; away from any that was found again, nothing moves.
pub fn match_patches(own: &[[u8; 3]], picture: &[[u8; 3]], mask: &[bool], width: u32, max_px: f64) -> (Vec<[f32; 2]>, usize) {
    let (w, h) = (width as i32, (own.len() / width.max(1) as usize) as i32);
    let k = width as f64 / REFERENCE_WIDTH;
    // On large pictures a patch covers more pixels but isn't made of more.
    let gap = (k.round() as i32).max(1);
    let reach = max_px.ceil() as i32;
    let edge = PATCH * gap + reach + 1;
    let (own, picture): (Vec<f32>, Vec<f32>) = (own.iter().map(grey).collect(), picture.iter().map(grey).collect());
    let patch: Vec<i32> = (-PATCH..=PATCH).flat_map(|y| (-PATCH..=PATCH).map(move |x| (y * w + x) * gap)).collect();
    // A patch with its mean taken off, and its contrast.
    let read = |img: &[f32], at: i32, out: &mut Vec<f32>| -> f32 {
        out.clear();
        out.extend(patch.iter().map(|d| img[(at + d) as usize]));
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        out.iter_mut().for_each(|v| *v -= mean);
        (out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32).sqrt()
    };
    let spacing = ((10.0 * k).round() as i32).max(4);
    let places: Vec<(i32, i32)> = (edge..h - edge)
        .step_by(spacing as usize)
        .flat_map(|y| (edge..w - edge).step_by(spacing as usize).map(move |x| (x, y)))
        .filter(|(x, y)| patch.iter().all(|d| mask[(y * w + x + d) as usize]))
        .collect();
    let side = 2 * reach + 1;
    let found: Vec<(i32, i32, [f32; 2])> = places
        .into_par_iter()
        .filter_map(|(x, y)| {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let ca = read(&own, y * w + x, &mut a);
            if ca < MIN_CONTRAST {
                return None;
            }
            let likeness: Vec<f32> = (0..side * side)
                .map(|i| {
                    let cb = read(&picture, (y + i / side - reach) * w + x + i % side - reach, &mut b);
                    let both = a.iter().zip(&b).map(|(p, q)| p * q).sum::<f32>() / a.len() as f32;
                    if cb < MIN_CONTRAST { 0.0 } else { both / (ca * cb) }
                })
                .collect();
            let best = (0..side * side).max_by(|&p, &q| likeness[p as usize].total_cmp(&likeness[q as usize]))?;
            let (bx, by) = (best % side, best / side);
            // At the rim of what was searched, a better place may lie beyond it.
            if bx == 0 || by == 0 || bx + 1 == side || by + 1 == side {
                return None;
            }
            let at = |dx: i32, dy: i32| likeness[((by + dy) * side + bx + dx) as usize];
            let near = 2 * gap;
            let rival = (0..side * side)
                .filter(|i| (i % side - bx).abs() > near || (i / side - by).abs() > near)
                .map(|i| likeness[i as usize])
                .fold(f32::MIN, f32::max);
            if at(0, 0) < MIN_LIKENESS || at(0, 0) - rival < MIN_LEAD {
                return None;
            }
            // The top of the parabola through the best place and its neighbours.
            let between = |lo: f32, hi: f32| {
                let bend = lo + hi - 2.0 * at(0, 0);
                if bend < -1e-6 { (0.5 * (lo - hi) / bend).clamp(-0.5, 0.5) } else { 0.0 }
            };
            let mv = [(bx - reach) as f32 + between(at(-1, 0), at(1, 0)), (by - reach) as f32 + between(at(0, -1), at(0, 1))];
            Some((x, y, mv))
        })
        .collect();
    // What moves quite differently from the patches around it was found in the wrong place.
    let near = 4 * spacing;
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let kept: Vec<_> = found
        .iter()
        .filter(|(x, y, mv)| {
            let around: Vec<_> = found.iter().filter(|o| (o.0 - x).abs() <= near && (o.1 - y).abs() <= near).collect();
            let usual: [f32; 2] = std::array::from_fn(|c| median(around.iter().map(|o| o.2[c]).collect()));
            ((mv[0] - usual[0]).hypot(mv[1] - usual[1]) as f64) < (2.5 * k).max(1.0)
        })
        .collect();
    if kept.is_empty() {
        return (vec![[0.0; 2]; own.len()], 0);
    }
    // Each patch moves the area around it; between patches the moves run into each other.
    let sigma = 1.6 * spacing as f64;
    let mut spread = [vec![0.0f32; own.len()], vec![0.0; own.len()], vec![0.0; own.len()]];
    for (x, y, mv) in &kept {
        let i = (y * w + x) as usize;
        (spread[0][i], spread[1][i], spread[2][i]) = (mv[0], mv[1], 1.0);
    }
    let [dx, dy, weight] = spread.map(|s| gaussian(&s, w as usize, h as usize, sigma));
    // Where only the far tail of one patch reaches, its move fades to none.
    let faint = (0.1 / (std::f64::consts::TAU * sigma * sigma)) as f32;
    let field = (0..own.len())
        .map(|i| {
            let mv = [dx[i], dy[i]].map(|v| v / (weight[i] + faint));
            let len = mv[0].hypot(mv[1]);
            mv.map(|v| if len > max_px as f32 { v * max_px as f32 / len } else { v })
        })
        .collect();
    (field, kept.len())
}

/// The view with its picture laid onto the model. The camera stays; the picture is resampled once.
pub fn align(view: &View, mesh: &PaintMesh, view_pos: &[DVec3], texture: &RgbaImage) -> (View, AlignReport) {
    let (w, h) = view.image.dimensions();
    let max_px = MAX_SHIFT_PX * w as f64 / REFERENCE_WIDTH;
    let (seen, own) = own_colours(view, mesh, view_pos, texture);
    let cut: Vec<bool> = view.image.pixels().map(|p| p.0[3] > 127).collect();
    let fit = fit_outlines(&seen, &cut, w, max_px.round() as i32);
    let centre_of = |i: u32| [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
    let laid: Vec<[f64; 4]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let p = fit.apply(centre_of(i));
            sample(&view.image, p[0], p[1])
        })
        .collect();
    let colours: Vec<[u8; 3]> = laid.par_iter().map(|c| [c[0], c[1], c[2]].map(|v| v.round() as u8)).collect();
    let both: Vec<bool> = seen.iter().zip(&laid).map(|(s, c)| *s && c[3] > 127.0).collect();
    let (field, matches) = match_patches(&own, &colours, &both, w, max_px);
    let mut out = view.clone();
    out.image.as_mut().par_chunks_mut(4).enumerate().for_each(|(i, px)| {
        let p = centre_of(i as u32);
        let p = fit.apply([p[0] + field[i][0] as f64, p[1] + field[i][1] as f64]);
        px.copy_from_slice(&Rgba(sample(&view.image, p[0], p[1]).map(|v| v.round() as u8)).0);
    });
    let report =
        AlignReport { scale: fit.scale, dx: fit.shift[0], dy: fit.shift[1], iou_before: fit.iou_before, iou_after: fit.iou_after, matches };
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shape that is neither round nor even: a disc with a box at its side.
    fn shape(scale: f64, at: [f64; 2]) -> Vec<bool> {
        (0..200 * 160)
            .map(|i| {
                let (x, y) = (((i % 200) as f64 + 0.5 - at[0]) / scale, ((i / 200) as f64 + 0.5 - at[1]) / scale);
                x.hypot(y) < 50.0 || (x > 0.0 && x < 75.0 && y.abs() < 12.0)
            })
            .collect()
    }

    #[test]
    fn outlines_are_laid_onto_each_other() {
        let model = shape(1.0, [90.0, 80.0]);
        let moved = fit_outlines(&model, &shape(1.0, [93.0, 78.0]), 200, 6);
        assert_eq!((moved.scale, moved.shift), (1.0, [3, -2]), "{moved:?}");
        assert!(moved.iou_before < 0.95 && moved.iou_after > 0.99);
        let grown = fit_outlines(&model, &shape(1.02, [90.0, 80.0]), 200, 6);
        assert!((grown.scale - 1.02).abs() < 0.0051 && grown.iou_after > 0.98, "{grown:?}");
        assert_eq!(fit_outlines(&model, &model, 200, 6).shift, [0, 0]);
    }

    #[test]
    fn another_shape_is_left_alone() {
        let far = fit_outlines(&shape(1.0, [90.0, 80.0]), &shape(0.5, [60.0, 60.0]), 200, 6);
        assert_eq!((far.scale, far.shift, far.iou_after), (1.0, [0, 0], far.iou_before));
        assert_eq!(fit_outlines(&[false; 400], &[false; 400], 20, 6).shift, [0, 0]);
    }

    /// Smooth random spots, looked at with an offset.
    fn spots(dx: f64, dy: f64) -> Vec<[u8; 3]> {
        (0..160 * 160)
            .map(|i| {
                let (x, y) = ((i % 160) as f64 + dx, (i / 160) as f64 + dy);
                let v = (x * 0.31 + (y * 0.17).sin() * 3.0).sin() + (y * 0.37 + (x * 0.11).cos() * 4.0).cos();
                [(127.0 + 60.0 * v) as u8; 3]
            })
            .collect()
    }

    #[test]
    fn patches_are_found_again() {
        // What the model has at p, the picture has 2.5 to the right and 1 up from there.
        let (field, n) = match_patches(&spots(2.5, -1.0), &spots(0.0, 0.0), &[true; 160 * 160], 160, 6.0);
        assert!(n > 20, "{n}");
        let mid = field[80 * 160 + 80];
        assert!((mid[0] - 2.5).abs() < 0.2 && (mid[1] + 1.0).abs() < 0.2, "{mid:?}");
        let (still, none) = match_patches(&vec![[90; 3]; 160 * 160], &spots(0.0, 0.0), &[true; 160 * 160], 160, 6.0);
        assert!(none == 0 && still.iter().all(|m| *m == [0.0; 2]), "plain colour has nothing to match");
    }

    #[test]
    fn a_blur_loses_nothing() {
        let mut v = vec![0.0f32; 31 * 25];
        v[12 * 31 + 15] = 1.0;
        let b = gaussian(&v, 31, 25, 2.5);
        assert!((b.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(b[12 * 31 + 15] > b[12 * 31 + 17] && (b[12 * 31 + 17] - b[14 * 31 + 15]).abs() < 1e-7);
        assert_eq!(gaussian(&v, 31, 25, 0.0), v);
    }
}
