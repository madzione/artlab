//! Pixel Match: puts the real pixels of the pictures a model was built from onto it (docs/images-for-3d.md#pixel-match).
//!
//! Each texel of the model's texture is a point of its surface. A camera that is known tells where a picture shows that point, and
//! a trust between 0 and 1 says how much the picture knows about it: nothing where the point faces away or something is in front
//! of it, little along outlines, where a pixel of error paints the background onto the model. What the pictures leave open keeps
//! the model's own paint, moved towards their colours so that nobody sees where one ends and the other begins.
//!
//! There are two frames. artlab's models stand upright (y up, front +z). pixal3d.cpp's cameras see the model with z up and its
//! front at −y; [`to_view_space`] leads there, and everything named `view_pos` or `points` is in that frame.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::{DMat4, DVec3, DVec4};
use image::{RgbaImage, imageops::FilterType};
use rayon::prelude::*;

use crate::mesh::V3;
use crate::view_align::gaussian;

/// A picture and the camera that sees the model as it does.
#[derive(Clone)]
pub struct View {
    /// Its alpha is the cut-out.
    pub image: RgbaImage,
    /// x is right, y up, and the camera looks along its −z.
    pub cam_to_world: DMat4,
    /// From the left to the right edge, in radians.
    pub fov_x: f64,
    pub name: String,
}

impl View {
    /// Focal length in pixels.
    pub fn focal_px(&self) -> f64 {
        self.image.width() as f64 * 0.5 / (self.fov_x * 0.5).tan()
    }

    pub fn position(&self) -> DVec3 {
        self.cam_to_world.w_axis.truncate()
    }

    /// Where a point given in the camera's own frame is in the picture (x, y; the first pixel's middle is at 0.5), and how far in
    /// front of the camera.
    pub fn project_cam(&self, p: DVec3) -> (f64, f64, f64) {
        let ahead = -p.z;
        let k = self.focal_px() / ahead;
        (self.image.width() as f64 * 0.5 + p.x * k, self.image.height() as f64 * 0.5 - p.y * k, ahead)
    }
}

/// The pictures and cameras kept beside a model (`transforms.json`), and the scale between the model and their frame.
pub fn load_views(dir: &Path) -> Result<(Vec<View>, f64)> {
    #[derive(serde::Deserialize)]
    struct Frame {
        file_path: String,
        transform_matrix: [[f64; 4]; 4],
        camera_angle_x: Option<f64>,
    }
    #[derive(serde::Deserialize)]
    struct Transforms {
        camera_angle_x: Option<f64>,
        mesh_scale: Option<f64>,
        frames: Vec<Frame>,
    }
    let path = dir.join("transforms.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let t: Transforms = serde_json::from_str(&text).with_context(|| format!("{} is no camera file", path.display()))?;
    ensure!(!t.frames.is_empty(), "{} lists no pictures", path.display());
    let views = t.frames.into_iter().map(|f| {
        let file = dir.join(&f.file_path);
        Ok(View {
            image: image::open(&file).with_context(|| format!("reading {}", file.display()))?.to_rgba8(),
            cam_to_world: DMat4::from_cols_array_2d(&f.transform_matrix).transpose(),
            fov_x: f.camera_angle_x.or(t.camera_angle_x).with_context(|| format!("{} has no field of view", path.display()))?,
            name: f.file_path,
        })
    });
    Ok((views.collect::<Result<_>>()?, t.mesh_scale.unwrap_or(1.0)))
}

/// From artlab's upright frame to the one the cameras are in.
pub fn to_view_space([x, y, z]: V3, mesh_scale: f64) -> DVec3 {
    DVec3::new(x as f64, -z as f64, y as f64) / mesh_scale
}

/// The camera a single picture is built with: 20° of view, 2.836 units in front of the model.
pub fn gauge_camera() -> DMat4 {
    // Right is right, the picture's up is z, and looking along +y the camera's back is −y.
    DMat4::from_cols(DVec4::X, DVec4::Z, DVec4::NEG_Y, DVec4::new(0.0, -2.835_640_91, 0.0, 1.0))
}

/// Which triangle is in front at each pixel.
pub struct Raster {
    pub width: u32,
    pub height: u32,
    /// Its index, or [`NONE`].
    pub face: Vec<u32>,
    /// Where in the triangle the pixel's middle is: the shares of its corners.
    pub bary: Vec<[f32; 3]>,
    /// Infinite where nothing is.
    pub depth: Vec<f32>,
}

pub const NONE: u32 = u32::MAX;

impl Raster {
    pub fn seen(&self, i: usize) -> bool {
        self.face[i] != NONE
    }
}

/// Draw `n` triangles: `tri` gives the corners in pixels and their depths. A pixel belongs to the nearest triangle its middle is in,
/// edges included, so neighbours leave no gaps; of two just as near, to the first.
pub fn rasterize(n: usize, tri: impl Fn(usize) -> ([[f64; 2]; 3], [f64; 3]) + Sync, width: u32, height: u32) -> Raster {
    const BAND: usize = 32;
    let (w, h) = (width as usize, height as usize);
    let shapes: Vec<([[f64; 2]; 3], [f64; 3])> = (0..n).into_par_iter().map(&tri).collect();
    // Which triangles touch each band of rows, so that bands can be drawn side by side.
    let mut in_band: Vec<Vec<u32>> = vec![vec![]; h.div_ceil(BAND)];
    for (i, (p, d)) in shapes.iter().enumerate() {
        if !p.iter().flatten().chain(d).all(|v| v.is_finite()) {
            continue;
        }
        let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c[1]), hi.max(c[1])));
        if hi < 0.0 || lo > h as f64 {
            continue;
        }
        let last = (hi as usize).min(h.saturating_sub(1)) / BAND;
        in_band[lo.max(0.0) as usize / BAND..]
            .iter_mut()
            .take(last + 1 - (lo.max(0.0) as usize / BAND).min(last))
            .for_each(|b| b.push(i as u32));
    }
    let mut out = Raster { width, height, face: vec![NONE; w * h], bary: vec![[0.0; 3]; w * h], depth: vec![f32::INFINITY; w * h] };
    let bands = out.face.par_chunks_mut(BAND * w).zip(out.bary.par_chunks_mut(BAND * w)).zip(out.depth.par_chunks_mut(BAND * w));
    bands.zip(&in_band).enumerate().for_each(|(band, (((face, bary), depth), triangles))| {
        let first_row = band * BAND;
        let rows = face.len() / w;
        for &t in triangles {
            let (p, d) = &shapes[t as usize];
            // Twice the area the point spans with an edge; over the triangle's own that is the share of the corner opposite.
            let span = |a: [f64; 2], b: [f64; 2], x: f64, y: f64| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
            let whole = span(p[0], p[1], p[2][0], p[2][1]);
            if whole.abs() < 1e-12 {
                continue;
            }
            let bounds = |k: usize| p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), c| (lo.min(c[k]), hi.max(c[k])));
            let ((x0, x1), (y0, y1)) = (bounds(0), bounds(1));
            // Pixels whose middle can be inside.
            let from = |v: f64| (v - 0.5).ceil().max(0.0) as usize;
            let to = |v: f64, end: usize| ((v - 0.5).floor() + 1.0).clamp(0.0, end as f64) as usize;
            for row in from(y0).max(first_row)..to(y1, first_row + rows) {
                for col in from(x0)..to(x1, w) {
                    let (x, y) = (col as f64 + 0.5, row as f64 + 0.5);
                    let b = [span(p[1], p[2], x, y) / whole, span(p[2], p[0], x, y) / whole, span(p[0], p[1], x, y) / whole];
                    if b.iter().any(|s| *s < -1e-9) {
                        continue;
                    }
                    let z = (b[0] * d[0] + b[1] * d[1] + b[2] * d[2]) as f32;
                    let i = (row - first_row) * w + col;
                    if z < depth[i] {
                        (face[i], bary[i], depth[i]) = (t, b.map(|s| s as f32), z);
                    }
                }
            }
        }
    });
    out
}

/// A view's own look at the mesh.
pub fn view_raster(view: &View, view_pos: &[DVec3], triangles: &[[u32; 3]]) -> Raster {
    let to_cam = view.cam_to_world.inverse();
    let at: Vec<(f64, f64, f64)> = view_pos.par_iter().map(|p| view.project_cam(to_cam.transform_point3(*p))).collect();
    let (w, h) = view.image.dimensions();
    let mut r = rasterize(
        triangles.len(),
        |t| {
            let c = triangles[t].map(|i| at[i as usize]);
            // What reaches behind the camera isn't drawn.
            let depth = if c.iter().all(|p| p.2 > 1e-6) { c.map(|p| p.2) } else { [f64::NAN; 3] };
            (c.map(|p| [p.0, p.1]), depth)
        },
        w,
        h,
    );
    // Seen in perspective, the middle of a triangle isn't the middle of its image.
    r.bary.par_iter_mut().zip(&mut r.depth).zip(&r.face).filter(|(_, f)| **f != NONE).for_each(|((b, d), f)| {
        let c = triangles[*f as usize].map(|i| at[i as usize].2);
        let near: [f64; 3] = std::array::from_fn(|k| b[k] as f64 / c[k]);
        let all: f64 = near.iter().sum();
        *b = near.map(|v| (v / all) as f32);
        *d = (1.0 / all) as f32;
    });
    r
}

/// For each pixel of a mask, how many steps (up, down, left or right) lead out of it, counting no further than `limit`: 0 outside,
/// 1 at its edge. Outside the picture is outside the mask.
pub fn depth_inside(mask: &[bool], width: u32, height: u32, limit: u32) -> Vec<u32> {
    let (w, h) = (width as usize, height as usize);
    let mut d = vec![0u32; w * h];
    // One sweep brings the way out to the left and above, one back that to the right and below.
    for i in (0..w * h).filter(|i| mask[*i]) {
        let left = if i % w > 0 { d[i - 1] } else { 0 };
        let above = if i >= w { d[i - w] } else { 0 };
        d[i] = left.min(above) + 1;
    }
    for i in (0..w * h).rev().filter(|i| mask[*i]) {
        let right = if i % w + 1 < w { d[i + 1] } else { 0 };
        let below = if i + w < w * h { d[i + w] } else { 0 };
        d[i] = d[i].min(right.min(below) + 1);
    }
    d.iter_mut().for_each(|v| *v = (*v).min(limit));
    d
}

/// Pixels at either side of a step in depth of more than `jump`: an ear before a head. The outline itself isn't one.
fn at_steps(depth: &[f32], width: u32, jump: f32) -> Vec<bool> {
    let w = width as usize;
    let step = |a: usize, b: usize| depth[a].is_finite() && depth[b].is_finite() && (depth[a] - depth[b]).abs() > jump;
    let mut out = vec![false; depth.len()];
    for i in 0..depth.len() {
        for next in [(i % w + 1 < w).then_some(i + 1), (i + w < depth.len()).then_some(i + w)].into_iter().flatten() {
            if step(i, next) {
                (out[i], out[next]) = (true, true);
            }
        }
    }
    out
}

/// 0 up to `lo`, 1 from `hi` on, with a soft start and end between.
pub fn smoothstep(v: f64, lo: f64, hi: f64) -> f64 {
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The colour at a place between pixels (the first one's middle is at 0.5), 0 to 255. Outside, the nearest edge's.
pub fn sample(img: &RgbaImage, x: f64, y: f64) -> [f64; 4] {
    let (w, h) = (img.width(), img.height());
    let (x, y) = ((x - 0.5).clamp(0.0, (w - 1) as f64), (y - 0.5).clamp(0.0, (h - 1) as f64));
    let (x0, y0) = (x as u32, y as u32);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let corners = [(x0, y0, (1.0 - fx) * (1.0 - fy)), (x1, y0, fx * (1.0 - fy)), (x0, y1, (1.0 - fx) * fy), (x1, y1, fx * fy)];
    std::array::from_fn(|k| corners.iter().map(|&(x, y, s)| img.get_pixel(x, y).0[k] as f64 * s).sum())
}

/// When a picture is to be trusted.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// How squarely the surface faces the camera (cosine): below the first it isn't trusted, from the second on fully.
    pub facing_low: f64,
    pub facing_high: f64,
    /// Pixels from the model's outline inwards over which trust grows.
    pub edge_px: u32,
    /// The same from the picture's cut-out and from edges within the model, as shares of the picture's width. 0 turns one off.
    pub cutout_edge: f64,
    pub inner_edge: f64,
    /// What counts as an edge within the model: a step in depth of this share of the model's size.
    pub inner_jump: f64,
    /// A point further behind the surface seen than this share of the model's size is hidden.
    pub depth_tolerance: f64,
    /// Lead the model's own paint towards the pictures' colours place by place, not all alike.
    pub local_colour: bool,
    /// Lay each picture onto the model first ([`crate::view_align`]).
    pub align: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let eight_pixels = 8.0 / 768.0;
        Settings {
            facing_low: 0.25,
            facing_high: 0.6,
            edge_px: 6,
            cutout_edge: eight_pixels,
            inner_edge: eight_pixels,
            inner_jump: 0.02,
            depth_tolerance: 0.004,
            local_colour: true,
            align: true,
        }
    }
}

/// The model to paint, upright and as large as its cameras know it.
pub struct PaintMesh<'a> {
    pub positions: &'a [V3],
    pub normals: &'a [V3],
    pub uvs: &'a [[f32; 2]],
    pub triangles: &'a [[u32; 3]],
}

impl PaintMesh<'_> {
    pub fn view_positions(&self, mesh_scale: f64) -> Vec<DVec3> {
        self.positions.iter().map(|&p| to_view_space(p, mesh_scale)).collect()
    }

    /// 1 when the normals point outwards, −1 when inwards, 0 when there is no telling because the mesh isn't closed.
    pub fn outward_sign(&self) -> f64 {
        let v = |p: V3| DVec3::from(p.map(f64::from));
        let middle = self.positions.iter().map(|&p| v(p)).sum::<DVec3>() / self.positions.len().max(1) as f64;
        // Over a closed surface all directions cancel out, and what the normals see of the points adds up to the volume.
        let (mut sum, mut area, mut volume) = (DVec3::ZERO, 0.0, 0.0);
        for t in self.triangles {
            let p = t.map(|i| v(self.positions[i as usize]) - middle);
            let flat = (p[1] - p[0]).cross(p[2] - p[0]) * 0.5;
            let n = t.iter().map(|&i| v(self.normals[i as usize])).sum::<DVec3>();
            let out = if n.dot(flat) < 0.0 { -flat } else { flat };
            sum += out;
            area += out.length();
            volume += out.dot(p[0] + p[1] + p[2]) / 9.0;
        }
        if area <= 0.0 || sum.length() > 0.02 * area || volume.abs() < 1e-3 * area.powf(1.5) { 0.0 } else { volume.signum() }
    }
}

/// Largest side of the box around points.
fn size_of(points: &[DVec3]) -> f64 {
    let (lo, hi) = points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    (hi - lo).max_element().max(1e-9)
}

/// Vertices in the same place get the same number (a texture's seams repeat them): the number of each, and how many there are.
pub fn weld(positions: &[V3]) -> (Vec<u32>, usize) {
    let mut numbers = std::collections::HashMap::with_capacity(positions.len());
    let of = positions
        .iter()
        .map(|p| {
            let next = numbers.len() as u32;
            // Adding 0 makes −0 the same place as 0.
            *numbers.entry(p.map(|c| (c + 0.0).to_bits())).or_insert(next)
        })
        .collect();
    (of, numbers.len())
}

/// The surface behind each texel of a square texture that a triangle covers.
pub struct Texels {
    pub size: u32,
    /// Which texel, row by row.
    pub index: Vec<u32>,
    pub face: Vec<u32>,
    pub bary: Vec<[f32; 3]>,
    pub points: Vec<DVec3>,
    pub normals: Vec<DVec3>,
}

impl Texels {
    pub fn new(mesh: &PaintMesh, view_pos: &[DVec3], size: u32) -> Self {
        let uv = |t: usize| mesh.triangles[t].map(|i| mesh.uvs[i as usize].map(|c| c as f64 * size as f64));
        let r = rasterize(mesh.triangles.len(), |t| (uv(t), [0.0; 3]), size, size);
        let index: Vec<u32> = (0..size * size).filter(|i| r.seen(*i as usize)).collect();
        let face: Vec<u32> = index.iter().map(|&i| r.face[i as usize]).collect();
        let bary: Vec<[f32; 3]> = index.iter().map(|&i| r.bary[i as usize]).collect();
        let (points, normals) = face
            .par_iter()
            .zip(&bary)
            .map(|(&f, b)| {
                let corners = mesh.triangles[f as usize].map(|i| i as usize);
                let mix = |of: &dyn Fn(usize) -> DVec3| (0..3).map(|k| of(corners[k]) * b[k] as f64).sum::<DVec3>();
                (mix(&|i| view_pos[i]), mix(&|i| to_view_space(mesh.normals[i], 1.0)).normalize_or_zero())
            })
            .unzip();
        Texels { size, index, face, bary, points, normals }
    }
}

/// How much `view` is trusted at each texel (0 to 1), and the colour its picture has there. `outward` is the mesh's
/// [`PaintMesh::outward_sign`].
pub fn view_weights(
    texels: &Texels,
    view: &View,
    view_pos: &[DVec3],
    triangles: &[[u32; 3]],
    s: &Settings,
    outward: f64,
) -> (Vec<f32>, Vec<[f32; 3]>) {
    let r = view_raster(view, view_pos, triangles);
    let (w, h) = view.image.dimensions();
    let to_cam = view.cam_to_world.inverse();
    // Depths are the camera's, whose units may differ from the model's.
    let size = size_of(view_pos) * to_cam.transform_vector3(DVec3::X).length();

    // What speaks against a pixel itself, whatever point it shows: a map with 0 at edges, grown towards 1 away from them.
    let mut trust: Vec<f32> = view.image.pixels().map(|p| p.0[3] as f32 / 255.0).collect();
    let mut fade = |mask: Vec<bool>, px: u32| {
        if px > 0 {
            let away = depth_inside(&mask, w, h, px + 1);
            trust.par_iter_mut().zip(away).for_each(|(t, d)| *t *= smoothstep(d as f64, 0.0, px as f64 + 1.0) as f32);
        }
    };
    let pixels = |share: f64| (share * w as f64).round() as u32;
    fade(r.face.iter().map(|f| *f != NONE).collect(), s.edge_px);
    fade(view.image.pixels().map(|p| p.0[3] > 127).collect(), pixels(s.cutout_edge));
    if s.inner_edge > 0.0 {
        fade(at_steps(&r.depth, w, (s.inner_jump * size) as f32).iter().map(|e| !e).collect(), pixels(s.inner_edge));
    }

    let hidden_behind = s.depth_tolerance * size;
    let eye = view.position();
    texels
        .points
        .par_iter()
        .zip(&texels.normals)
        .map(|(p, n)| {
            const NOTHING: (f32, [f32; 3]) = (0.0, [0.0; 3]);
            let towards = n.dot((eye - *p).normalize_or_zero());
            let facing = smoothstep(if outward == 0.0 { towards.abs() } else { towards * outward }, s.facing_low, s.facing_high);
            let (x, y, depth) = view.project_cam(to_cam.transform_point3(*p));
            if facing <= 0.0 || depth <= 0.0 || x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                return NOTHING;
            }
            let i = y as usize * w as usize + x as usize;
            if depth > r.depth[i] as f64 + hidden_behind || trust[i] <= 0.0 {
                return NOTHING;
            }
            let c = sample(&view.image, x, y);
            (facing as f32 * trust[i], [c[0] as f32, c[1] as f32, c[2] as f32])
        })
        .unzip()
}

/// From this trust on, a texel's picture is taken at its word.
const SURE: f32 = 0.9;

/// What to add to the model's own colour at each texel to lead it towards the pictures. The difference is known where a picture is
/// trusted. From there it spreads over the surface and wears off to the usual difference, so that a cheek the camera saw in warm
/// light doesn't turn the boots orange. None when the pictures are trusted almost nowhere.
pub fn local_colour_offset(
    positions: &[V3],
    triangles: &[[u32; 3]],
    texels: &Texels,
    own: &[[f32; 3]],
    photo: &[[f32; 3]],
    weight: &[f32],
) -> Option<Vec<[f32; 3]>> {
    /// How far a difference carries, as a share of the model's size.
    const REACH: f64 = 0.15;
    let sure: Vec<usize> = (0..weight.len()).filter(|&t| weight[t] >= SURE).collect();
    if sure.len() < 200.max(weight.len() / 500) {
        return None;
    }
    let off = |t: usize, k: usize| photo[t][k] - own[t][k];
    let usual: [f32; 3] = std::array::from_fn(|k| {
        let mut v: Vec<f32> = sure.iter().map(|&t| off(t, k)).collect();
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    });
    let (place, count) = weld(positions);
    let corners = |t: usize| triangles[texels.face[t] as usize].map(|i| place[i as usize] as usize);
    let (mut known, mut sum) = (vec![0.0f64; count], vec![[0.0f64; 3]; count]);
    for &t in &sure {
        for (v, b) in corners(t).into_iter().zip(texels.bary[t]) {
            known[v] += b as f64;
            // Lettering the model lacks is no difference in light: what stands out by far counts as far less.
            (0..3).for_each(|k| sum[v][k] += b as f64 * (off(t, k) - usual[k]).clamp(-60.0, 60.0) as f64);
        }
    }
    let mut around: Vec<Vec<u32>> = vec![vec![]; count];
    let (mut length, mut edges) = (0.0f64, 0usize);
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (p, q) = (positions[a as usize], positions[b as usize]);
            length += crate::mesh::len(crate::mesh::sub(p, q)) as f64;
            edges += 1;
            let (a, b) = (place[a as usize], place[b as usize]);
            if a != b {
                around[a as usize].push(b);
                around[b as usize].push(a);
            }
        }
    }
    around.par_iter_mut().for_each(|n| {
        n.sort_unstable();
        n.dedup();
    });
    let size = size_of(&positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect::<Vec<_>>());
    let steps = (REACH * size / (length / edges.max(1) as f64).max(1e-12)).max(1.0);
    // A vertex is held to what its texels say, and all are drawn a little towards no difference.
    let typical = known.iter().sum::<f64>() / known.iter().filter(|k| **k > 0.0).count().max(1) as f64;
    let sureness: Vec<f64> = known.iter().map(|k| (k / typical).min(1.0)).collect();
    let hold: Vec<f64> = sureness.iter().map(|s| s + 1.0 / (steps * steps)).collect();
    let spread: Vec<Vec<f64>> = (0..3usize)
        .into_par_iter()
        .map(|k| {
            let pull: Vec<f64> = (0..count).map(|v| if known[v] > 0.0 { sureness[v] * sum[v][k] / known[v] } else { 0.0 }).collect();
            relax(&around, &hold, &pull, 400, 1e-4)
        })
        .collect();
    Some(
        (0..weight.len())
            .into_par_iter()
            .map(|t| {
                let c = corners(t);
                std::array::from_fn(|k| usual[k] + (0..3).map(|j| spread[k][c[j]] as f32 * texels.bary[t][j]).sum::<f32>())
            })
            .collect(),
    )
}

/// Values for the points of a net that differ little from their neighbours' while each is held, as firmly as `hold` says, to
/// `pull / hold`: the solution of `(L + diag(hold)) x = pull` with the net's Laplacian L, by conjugate gradients with a diagonal
/// preconditioner. Stops when what is left is `rtol` of the start. A point without neighbours or hold stays 0.
pub fn relax(around: &[Vec<u32>], hold: &[f64], pull: &[f64], max_iter: usize, rtol: f64) -> Vec<f64> {
    let diagonal: Vec<f64> = around.iter().zip(hold).map(|(n, h)| n.len() as f64 + h).collect();
    let apply = |x: &[f64]| -> Vec<f64> {
        (0..x.len()).into_par_iter().map(|i| diagonal[i] * x[i] - around[i].iter().map(|&j| x[j as usize]).sum::<f64>()).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let ease = |r: &[f64]| -> Vec<f64> { r.iter().zip(&diagonal).map(|(r, d)| if *d > 0.0 { r / d } else { 0.0 }).collect() };
    let mut x = vec![0.0; pull.len()];
    let mut left = pull.to_vec();
    let mut eased = ease(&left);
    let mut direction = eased.clone();
    let mut size = dot(&left, &eased);
    let enough = dot(&left, &left).sqrt() * rtol;
    for _ in 0..max_iter {
        if size <= 0.0 || dot(&left, &left).sqrt() <= enough {
            break;
        }
        let changed = apply(&direction);
        let step = size / dot(&direction, &changed).max(1e-300);
        x.iter_mut().zip(&direction).for_each(|(x, d)| *x += step * d);
        left.iter_mut().zip(&changed).for_each(|(l, c)| *l -= step * c);
        eased = ease(&left);
        let next = dot(&left, &eased);
        direction.iter_mut().zip(&eased).for_each(|(d, e)| *d = e + next / size * *d);
        size = next;
    }
    x
}

/// One gain and one offset per channel that give the model's own colours the pictures' mean and spread, measured where they are
/// trusted. Without enough to go by, no change.
pub fn fit_colour_match(own: &[[f32; 3]], photo: &[[f32; 3]], weight: &[f32]) -> ([f32; 3], [f32; 3]) {
    let all: f64 = weight.iter().map(|w| *w as f64).sum();
    if all < 100.0 {
        return ([1.0; 3], [0.0; 3]);
    }
    let of = |colours: &[[f32; 3]], k: usize| {
        let mean = colours.iter().zip(weight).map(|(c, w)| c[k] as f64 * *w as f64).sum::<f64>() / all;
        let var = colours.iter().zip(weight).map(|(c, w)| (c[k] as f64 - mean).powi(2) * *w as f64).sum::<f64>() / all;
        (mean, var.sqrt())
    };
    let fit: [(f32, f32); 3] = std::array::from_fn(|k| {
        let ((from, spread), (to, wanted)) = (of(own, k), of(photo, k));
        // Of a nearly plain colour the spread says nothing.
        let gain = if spread < 2.0 { 1.0 } else { (wanted / spread).clamp(0.6, 1.7) };
        (gain as f32, (to - gain * from) as f32)
    });
    (fit.map(|f| f.0), fit.map(|f| f.1))
}

/// What one picture gave.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub struct ViewReport {
    pub name: String,
    /// Share of the painted texels where it is all but fully trusted.
    pub trusted: f32,
    pub align: Option<crate::view_align::AlignReport>,
}

pub struct Painted {
    /// For every texel of the texture, how much of it is from pictures (0 to 1).
    pub trust: Vec<f32>,
    pub views: Vec<ViewReport>,
    /// The model's own paint was led towards the pictures place by place; otherwise all alike.
    pub local_colour: bool,
}

/// Paint `texture`, the model's base colour, from the pictures. Only texels with surface behind them change: what lies
/// between the charts has to be filled again afterwards.
pub fn paint(texture: &mut RgbaImage, mesh: &PaintMesh, views: &[View], mesh_scale: f64, s: &Settings) -> Painted {
    let (w, h) = texture.dimensions();
    if w == 0 || h == 0 {
        return Painted { trust: vec![], views: vec![], local_colour: false };
    }
    let size = w;
    let view_pos = mesh.view_positions(mesh_scale);
    let texels = Texels::new(mesh, &view_pos, size);
    let outward = mesh.outward_sign();
    let n = texels.index.len();
    let (mut doubt, mut sum, mut share) = (vec![1.0f32; n], vec![[0.0f32; 3]; n], vec![0.0f32; n]);
    let mut reports = Vec::with_capacity(views.len());
    for view in views {
        let laid = s.align.then(|| crate::view_align::align(view, mesh, &view_pos, texture));
        let (view, align) = laid.as_ref().map_or((view, None), |(v, r)| (v, Some(r.clone())));
        let (trust, colour) = view_weights(&texels, view, &view_pos, mesh.triangles, s, outward);
        let sure = trust.iter().filter(|t| **t >= SURE).count();
        reports.push(ViewReport { name: view.name.clone(), trusted: sure as f32 / n.max(1) as f32, align });
        for t in 0..n {
            // Where two pictures show a place, the one that sees it better has most of the say: a mean of both would blur.
            let say = trust[t] * trust[t];
            (0..3).for_each(|k| sum[t][k] += say * colour[t][k]);
            share[t] += say;
            doubt[t] *= 1.0 - trust[t];
        }
    }
    let photo: Vec<[f32; 3]> = sum.iter().zip(&share).map(|(c, s)| c.map(|v| if *s > 0.0 { v / s } else { 0.0 })).collect();
    let trust: Vec<f32> = doubt.iter().map(|d| 1.0 - d).collect();
    let map_y = |y: u32| -> u32 { if h == size { y } else { ((y as u64 * h as u64) / size as u64).min((h - 1) as u64) as u32 } };
    let own: Vec<[f32; 3]> = texels
        .index
        .iter()
        .map(|&i| {
            let c = texture.get_pixel(i % size, map_y(i / size)).0;
            [c[0], c[1], c[2]].map(f32::from)
        })
        .collect();
    let spread = if s.local_colour { local_colour_offset(mesh.positions, mesh.triangles, &texels, &own, &photo, &trust) } else { None };
    let (gain, offset) = if spread.is_some() { ([1.0; 3], [0.0; 3]) } else { fit_colour_match(&own, &photo, &trust) };
    let mut painted = vec![0.0; (size * size) as usize];
    for (t, &i) in texels.index.iter().enumerate() {
        let px = texture.get_pixel_mut(i % size, map_y(i / size));
        for k in 0..3 {
            let matched = own[t][k] * gain[k] + offset[k] + spread.as_ref().map_or(0.0, |s| s[t][k]);
            px.0[k] = (photo[t][k] * trust[t] + matched.clamp(0.0, 255.0) * (1.0 - trust[t])).round() as u8;
        }
        painted[i as usize] = trust[t];
    }
    Painted { trust: painted, views: reports, local_colour: spread.is_some() }
}

/// The trust as a picture: white is all from the pictures.
pub fn trust_image(trust: &[f32], size: u32) -> image::GrayImage {
    image::GrayImage::from_fn(size, size, |x, y| image::Luma([(trust[(y * size + x) as usize].clamp(0.0, 1.0) * 255.0).round() as u8]))
}

/// Take the relief out of a normal map where a picture was painted, which has its light and shade in it already. `blur_px` softens
/// the change from one to the other.
pub fn fade_normals(normal: &mut image::RgbImage, trust: &[f32], trust_size: u32, blur_px: f32) {
    let soft = gaussian(trust, trust_size as usize, trust_size as usize, blur_px as f64);
    let map = image::ImageBuffer::<image::Luma<f32>, _>::from_raw(trust_size, trust_size, soft).expect("a square of trust");
    let (w, h) = normal.dimensions();
    let map = if (w, h) == (trust_size, trust_size) { map } else { image::imageops::resize(&map, w, h, FilterType::Triangle) };
    for (n, t) in normal.pixels_mut().zip(map.pixels()) {
        let t = t.0[0].clamp(0.0, 1.0);
        for (c, flat) in n.0.iter_mut().zip([128.0f32, 128.0, 255.0]) {
            *c = (*c as f32 + (flat - *c as f32) * t).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauge_view(image: RgbaImage) -> View {
        View { image, cam_to_world: gauge_camera(), fov_x: 20f64.to_radians(), name: "front".into() }
    }

    fn see(view: &View, p: V3) -> (f64, f64, f64) {
        view.project_cam(view.cam_to_world.inverse().transform_point3(to_view_space(p, 1.0)))
    }

    #[test]
    fn the_gauge_camera_stands_in_front() {
        let view = gauge_view(RgbaImage::new(500, 500));
        let (x, y, d) = see(&view, [0.0; 3]);
        assert!((x - 250.0).abs() < 1e-6 && (y - 250.0).abs() < 1e-6 && (d - view.position().length()).abs() < 1e-9);
        // The front is nearer, up is up, and the character's left is on the right.
        assert!(see(&view, [0.0, 0.0, 0.4]).2 < d && see(&view, [0.0, 0.4, 0.0]).1 < y && see(&view, [0.4, 0.0, 0.0]).0 > x);
        // At its distance, 20° take in one unit.
        assert!((see(&view, [0.5, 0.0, 0.0]).0 - 500.0).abs() < 0.5);
    }

    #[test]
    fn the_nearest_triangle_wins_and_neighbours_meet() {
        let square = |t: usize| if t % 2 == 0 { [[0.0, 0.0], [70.0, 0.0], [70.0, 70.0]] } else { [[0.0, 0.0], [70.0, 70.0], [0.0, 70.0]] };
        // Two squares of two triangles, the second nearer but only over the left half.
        let r = rasterize(
            4,
            |t| {
                let p = square(t).map(|p| if t < 2 { p } else { [p[0] / 2.0, p[1]] });
                (p, [if t < 2 { 3.0 } else { 1.0 }; 3])
            },
            70,
            70,
        );
        assert!((0..70 * 70).all(|i| r.seen(i)), "no gap along the diagonal or between bands");
        assert!((0..70 * 70).all(|i| (r.depth[i] == 1.0) == (i % 70 < 35)));
        assert!(r.bary.iter().all(|b| (b.iter().sum::<f32>() - 1.0).abs() < 1e-5));
        let outside = rasterize(1, |_| ([[-9.0, -9.0], [-5.0, -9.0], [-5.0, -4.0]], [1.0; 3]), 8, 8);
        assert!((0..64).all(|i| !outside.seen(i) && outside.depth[i].is_infinite()));
    }

    #[test]
    fn the_way_out_is_counted() {
        // A 6×6 mask with a hole in one corner.
        let mut mask = vec![true; 36];
        mask[0] = false;
        let d = depth_inside(&mask, 6, 6, 9);
        assert_eq!((d[0], d[1], d[7], d[14], d[21]), (0, 1, 2, 3, 3));
        assert_eq!(depth_inside(&mask, 6, 6, 2)[14], 2);
    }

    #[test]
    fn a_step_in_depth_marks_both_sides() {
        let far = f32::INFINITY;
        assert_eq!(at_steps(&[1.0, 1.01, 1.5, far], 4, 0.1), [false, true, true, false]);
    }

    /// A unit cube with a face for each part of the texture, in a row.
    fn cube() -> (Vec<V3>, Vec<V3>, Vec<[f32; 2]>, Vec<[u32; 3]>) {
        let (mut p, mut n, mut uv, mut t) = (vec![], vec![], vec![], vec![]);
        for side in 0..6 {
            let (axis, sign) = (side / 2, if side % 2 == 0 { 1.0f32 } else { -1.0 });
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut q = [0.0; 3];
                (q[axis], q[(axis + 1) % 3], q[(axis + 2) % 3]) = (sign * 0.25, a * 0.25, b * 0.25);
                let mut m = [0.0; 3];
                m[axis] = sign;
                p.push(q);
                n.push(m);
                uv.push([(side as f32 + (a + 1.0) / 2.0) / 6.0, (b + 1.0) / 2.0]);
            }
            let i = side as u32 * 4;
            t.extend(if sign > 0.0 { [[i, i + 1, i + 2], [i, i + 2, i + 3]] } else { [[i, i + 2, i + 1], [i, i + 3, i + 2]] });
        }
        (p, n, uv, t)
    }

    #[test]
    fn normals_are_told_out_from_in() {
        let (p, mut n, uv, t) = cube();
        let sign = |n: &[V3], t: &[[u32; 3]]| PaintMesh { positions: &p, normals: n, uvs: &uv, triangles: t }.outward_sign();
        assert_eq!((sign(&n, &t), sign(&n, &t[2..])), (1.0, 0.0));
        n.iter_mut().for_each(|n| *n = n.map(|c| -c));
        assert_eq!(sign(&n, &t), -1.0);
        assert_eq!(weld(&p).1, 8);
    }

    #[test]
    fn only_what_the_picture_shows_is_painted() {
        let (p, n, uv, t) = cube();
        let mesh = PaintMesh { positions: &p, normals: &n, uvs: &uv, triangles: &t };
        let view = gauge_view(RgbaImage::from_pixel(256, 256, image::Rgba([200, 40, 40, 255])));
        let mut texture = RgbaImage::from_pixel(120, 120, image::Rgba([90, 90, 90, 255]));
        let done = paint(&mut texture, &mesh, &[view], 1.0, &Settings { align: false, local_colour: false, ..Default::default() });
        // Side 4 is +z, the front; its middle is painted, its rim and every other side aren't.
        assert_eq!(done.trust[60 * 120 + 90], 1.0);
        assert!(done.trust[60 * 120 + 80] < 0.9 && (0..120).filter(|x| x / 20 != 4).all(|x| done.trust[60 * 120 + x] == 0.0));
        assert_eq!(texture.get_pixel(90, 60).0, [200, 40, 40, 255]);
        assert!((0.05..0.17).contains(&done.views[0].trusted), "{:?}", done.views);
    }

    #[test]
    fn a_hidden_surface_takes_nothing() {
        // A second cube behind the first.
        let (mut p, mut n, mut uv, mut t) = cube();
        let front = p.len() as u32;
        p.extend(p.clone().into_iter().map(|q| [q[0] * 0.8, q[1] * 0.8, q[2] - 0.8]));
        n.extend(n.clone());
        uv.iter_mut().for_each(|u| u[1] *= 0.5);
        uv.extend(uv.clone().into_iter().map(|u| [u[0], u[1] + 0.5]));
        t.extend(t.clone().into_iter().map(|c| c.map(|i| i + front)));
        let mesh = PaintMesh { positions: &p, normals: &n, uvs: &uv, triangles: &t };
        let mut texture = RgbaImage::new(120, 120);
        let view = gauge_view(RgbaImage::from_pixel(256, 256, image::Rgba([255; 4])));
        let done = paint(&mut texture, &mesh, &[view], 1.0, &Settings { align: false, local_colour: false, ..Default::default() });
        assert!(done.trust[30 * 120 + 90] > 0.9 && done.trust[90 * 120 + 90] == 0.0);
    }

    #[test]
    fn a_difference_spreads_and_wears_off() {
        // A chain held to 1 at one end and drawn to 0 a little everywhere.
        let n = 60;
        let chain: Vec<Vec<u32>> =
            (0..n).map(|i: u32| [i.checked_sub(1), (i + 1 < n).then_some(i + 1)].into_iter().flatten().collect()).collect();
        let (mut hold, mut pull) = (vec![0.01; n as usize], vec![0.0; n as usize]);
        (hold[0], pull[0]) = (1000.0, 1000.0);
        let x = relax(&chain, &hold, &pull, 500, 1e-10);
        assert!((x[0] - 1.0).abs() < 0.01 && x.windows(2).all(|w| w[1] < w[0]) && x[59] < 0.02);
        // With a leak of 1/100 a value falls to 1/e in ten steps.
        assert!((x[10] / x[0] - (-1.0f64).exp()).abs() < 0.02, "{}", x[10]);
    }

    #[test]
    fn colours_get_the_pictures_mean_and_spread() {
        let own: Vec<[f32; 3]> = (0..500).map(|i| [(i % 90) as f32 + 20.0, 100.0, (i % 50) as f32]).collect();
        let photo: Vec<[f32; 3]> = own.iter().map(|c| [c[0] * 1.3 - 5.0, 140.0, c[2] * 0.8 + 30.0]).collect();
        let (gain, off) = fit_colour_match(&own, &photo, &[1.0; 500]);
        assert!((gain[0] - 1.3).abs() < 1e-3 && (off[0] + 5.0).abs() < 0.05, "{gain:?} {off:?}");
        assert!((gain[1], off[1]) == (1.0, 40.0) && (gain[2] - 0.8).abs() < 1e-3);
        assert_eq!(fit_colour_match(&own[..9], &photo[..9], &[1.0; 9]), ([1.0; 3], [0.0; 3]));
    }

    #[test]
    fn relief_goes_where_a_picture_was_painted() {
        let bumpy = image::Rgb([200, 60, 180]);
        let mut n = image::RgbImage::from_pixel(8, 8, bumpy);
        let trust: Vec<f32> = (0..64).map(|i| if i % 8 < 4 { 1.0 } else { 0.0 }).collect();
        fade_normals(&mut n, &trust, 8, 0.0);
        assert_eq!((n.get_pixel(0, 3).0, *n.get_pixel(7, 3)), ([128, 128, 255], bumpy));
        assert_eq!(trust_image(&trust, 8).get_pixel(0, 0).0, [255]);
    }
}
