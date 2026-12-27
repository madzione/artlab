//! UltraTex textures (docs/textures.md): the fixed six-view rig the model was trained on, the world-normal
//! maps it is conditioned on, the 3 × 2 grid it paints in, and the projection of the painted views
//! back into the model's UV atlas.
//!
//! The rig lives in pixal3d's view space ([`to_view_space`]: x right, front at −y, z up), which is
//! also the frame of UltraTex's cameras (Blender's, the camera looking down its own −z). The mesh is
//! centred and scaled to fill the views as the training renders do ([`Fit`]).

use glam::{DMat4, DVec3, DVec4};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;

use crate::pixel_match::{NONE, PaintMesh, Settings, Texels, View, sample, to_view_space, view_raster, view_weights};

/// Camera distance from the centre (the demo objects use 1.55–1.69).
pub const DISTANCE: f64 = 1.6;

/// Horizontal (= vertical) field of view: fx 6400 at 4096 px.
pub fn fov() -> f64 {
    2.0 * (2048.0f64 / 6400.0).atan()
}

/// Each view's cell (column, row) in the 3 × 2 grid: row 1 holds views 0, 1, 3, row 2 views 2, 4, 5.
pub const CELL: [(u32, u32); 6] = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1)];

/// What each view looks at, for file names and reports.
pub const VIEW_NAMES: [&str; 6] = ["front", "left", "back", "right", "top", "bottom"];

/// Camera-to-world of view `i` (0 front at −y, 1 at −x, 2 back at +y, 3 at +x, 4 top, 5 bottom),
/// exactly the poses of UltraTex's training data (`pose/00i.npy`) at `distance`.
pub fn camera(i: usize, distance: f64) -> DMat4 {
    let d = distance;
    // Columns: camera x, camera y (image up), camera z (towards the camera's back), position.
    let (x, y, z, p) = match i {
        0 => (DVec3::X, DVec3::Z, DVec3::NEG_Y, DVec3::new(0.0, -d, 0.0)),
        1 => (DVec3::NEG_Y, DVec3::Z, DVec3::NEG_X, DVec3::new(-d, 0.0, 0.0)),
        2 => (DVec3::NEG_X, DVec3::Z, DVec3::Y, DVec3::new(0.0, d, 0.0)),
        3 => (DVec3::Y, DVec3::Z, DVec3::X, DVec3::new(d, 0.0, 0.0)),
        4 => (DVec3::X, DVec3::Y, DVec3::Z, DVec3::new(0.0, 0.0, d)),
        5 => (DVec3::NEG_X, DVec3::Y, DVec3::NEG_Z, DVec3::new(0.0, 0.0, -d)),
        _ => panic!("UltraTex has six views, not {}", i + 1),
    };
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), DVec4::new(p.x, p.y, p.z, 1.0))
}

/// How far from the centre the mesh reaches in the views, as a share of half the frame. The
/// training renders fill 67–87 % of the frame with the object's long side (docs/textures.md).
pub const FILL: f64 = 0.85;

/// Centre and scale that put a mesh into the rig: centred on its bounding box, and scaled so that
/// in the view where it reaches farthest it reaches [`FILL`] of the way to the frame's edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub centre: DVec3,
    pub scale: f64,
}

impl Fit {
    pub fn of(points: &[DVec3]) -> Self {
        let (lo, hi) = points.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(a, b), &p| (a.min(p), b.max(p)));
        let extent = (hi - lo).max_element();
        let mut fit = Fit { centre: (lo + hi) / 2.0, scale: if extent > 0.0 { 1.0 / extent } else { 1.0 } };
        // Perspective makes the reach non-linear in the scale; a few rounds settle it.
        for _ in 0..6 {
            let reach = reach(points.iter().map(|&p| fit.apply(p)));
            if reach <= 0.0 || !reach.is_finite() {
                break;
            }
            fit.scale *= FILL / reach;
        }
        fit
    }

    pub fn apply(&self, p: DVec3) -> DVec3 {
        (p - self.centre) * self.scale
    }

    /// The mesh's vertices in the rig: view space, fitted.
    pub fn positions(mesh: &PaintMesh) -> (Fit, Vec<DVec3>) {
        let raw: Vec<DVec3> = mesh.positions.iter().map(|&p| to_view_space(p, 1.0)).collect();
        let fit = Fit::of(&raw);
        (fit, raw.into_iter().map(|p| fit.apply(p)).collect())
    }
}

/// How far points reach in the six views: the largest |x| or |y| in normalised image coordinates
/// (1 = the frame's edge). Infinite when a point is at or behind a camera.
pub fn reach(points: impl Iterator<Item = DVec3> + Clone) -> f64 {
    let t = (fov() / 2.0).tan();
    (0..6)
        .map(|i| {
            let w2c = camera(i, DISTANCE).inverse();
            points
                .clone()
                .map(|p| {
                    let c = w2c.transform_point3(p);
                    if -c.z <= 1e-9 { f64::INFINITY } else { c.x.abs().max(c.y.abs()) / (-c.z * t) }
                })
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

/// How a unit normal (in the rig's frame) becomes a colour. UltraTex's training normals are in each
/// asset's own frame, which varies (docs/textures.md), so any consistent choice should work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormalColours {
    /// glTF-like: R = x, G = up (z), B = y (towards the back).
    #[default]
    UpInGreen,
    /// The rig's own axes: R = x, G = y, B = z.
    Rig,
}

impl NormalColours {
    pub fn encode(self, n: DVec3) -> [u8; 3] {
        let c = match self {
            NormalColours::UpInGreen => [n.x, n.z, n.y],
            NormalColours::Rig => [n.x, n.y, n.z],
        };
        c.map(|v| ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8)
    }
}

/// An empty view of the rig, `size`² pixels.
pub fn rig_view(i: usize, size: u32) -> View {
    View { image: RgbaImage::new(size, size), cam_to_world: camera(i, DISTANCE), fov_x: fov(), name: VIEW_NAMES[i].to_string() }
}

/// Draw the fitted mesh in each of the six views, colouring each covered pixel with `shade(view,
/// face, barycentrics, normal facing the camera)`. Uncovered pixels stay transparent.
pub fn render_views(
    mesh: &PaintMesh,
    rig_pos: &[DVec3],
    size: u32,
    shade: impl Fn(usize, usize, [f32; 3], DVec3) -> [u8; 3] + Sync,
) -> Vec<RgbaImage> {
    let normals: Vec<DVec3> = mesh.normals.iter().map(|&n| to_view_space(n, 1.0)).collect();
    (0..6)
        .into_par_iter()
        .map(|i| {
            let view = rig_view(i, size);
            let r = view_raster(&view, rig_pos, mesh.triangles);
            let cam = view.position();
            let mut out = RgbaImage::new(size, size);
            for (px, (&f, &w)) in out.pixels_mut().zip(r.face.iter().zip(&r.bary)) {
                if f == NONE {
                    continue;
                }
                let t = mesh.triangles[f as usize];
                let p = (0..3).fold(DVec3::ZERO, |s, k| s + rig_pos[t[k] as usize] * w[k] as f64);
                let mut n = (0..3).fold(DVec3::ZERO, |s, k| s + normals[t[k] as usize] * w[k] as f64).normalize_or_zero();
                // Visible surface faces the camera; this also fixes inside-out or open meshes.
                if n.dot(cam - p) < 0.0 {
                    n = -n;
                }
                let c = shade(i, f as usize, w, n);
                *px = Rgba([c[0], c[1], c[2], 255]);
            }
            out
        })
        .collect()
}

/// The six world-normal maps UltraTex is conditioned on (alpha = the silhouette).
pub fn normal_views(mesh: &PaintMesh, rig_pos: &[DVec3], size: u32, colours: NormalColours) -> Vec<RgbaImage> {
    render_views(mesh, rig_pos, size, |_, _, _, n| colours.encode(n))
}

/// The mesh's own base colour (unlit) in the six views, for checking the projection.
pub fn colour_views(mesh: &PaintMesh, rig_pos: &[DVec3], texture: &RgbaImage, size: u32) -> Vec<RgbaImage> {
    let (tw, th) = (texture.width() as f64, texture.height() as f64);
    render_views(mesh, rig_pos, size, |_, f, w, _| {
        let t = mesh.triangles[f];
        let uv = (0..3).fold([0.0f64; 2], |s, k| {
            let q = mesh.uvs[t[k] as usize];
            [s[0] + q[0] as f64 * w[k] as f64, s[1] + q[1] as f64 * w[k] as f64]
        });
        let c = sample(texture, uv[0] * tw, uv[1] * th);
        [c[0], c[1], c[2]].map(|v| v.round().clamp(0.0, 255.0) as u8)
    })
}

/// Six `R`² views → one 3R × 2R grid (transparent stays transparent).
pub fn grid(views: &[RgbaImage]) -> RgbaImage {
    assert_eq!(views.len(), 6, "a grid needs six views");
    let r = views[0].width();
    let mut out = RgbaImage::new(3 * r, 2 * r);
    for (v, &(c, row)) in views.iter().zip(&CELL) {
        image::imageops::replace(&mut out, v, (c * r) as i64, (row * r) as i64);
    }
    out
}

/// A 3R × 2R grid → its six `R`² views.
pub fn ungrid(img: &RgbaImage) -> Vec<RgbaImage> {
    let r = img.width() / 3;
    assert_eq!(img.height(), 2 * r, "a grid is 3 × 2 square views");
    CELL.iter().map(|&(c, row)| image::imageops::crop_imm(img, c * r, row * r, r, r).to_image()).collect()
}

/// Projection settings for painted views: they match the mesh exactly (no alignment, no cut-out
/// edges), and the most frontal view should win where several see a texel.
pub fn projection_settings() -> Settings {
    Settings {
        facing_low: 0.1,
        facing_high: 0.9,
        edge_px: 2,
        cutout_edge: 0.0,
        inner_edge: 2.0 / 1024.0,
        inner_jump: 0.02,
        depth_tolerance: 0.004,
        local_colour: false,
        align: false,
    }
}

/// What a projection did.
pub struct Projected {
    /// How much of each atlas texel came from the views (0..1); 0 keeps the old texture.
    pub trust: Vec<f32>,
    /// Share of the covered texels some view painted at all, and fully.
    pub reached: f32,
    pub full: f32,
}

/// Paint `texture` (glTF UVs) from six views of the rig (`views[i]` seen by camera `i`; alpha marks
/// where the view painted). Texels several views see take a weighted mean; texels none sees keep
/// their colour. The caller refills the UV gutter afterwards.
pub fn project(texture: &mut RgbaImage, mesh: &PaintMesh, rig_pos: &[DVec3], views: &[RgbaImage], s: &Settings) -> Projected {
    let texels = Texels::new(mesh, rig_pos, texture.width());
    project_with_texels(texture, mesh, rig_pos, &texels, views, s)
}

fn project_with_texels(
    texture: &mut RgbaImage,
    mesh: &PaintMesh,
    rig_pos: &[DVec3],
    texels: &Texels,
    views: &[RgbaImage],
    s: &Settings,
) -> Projected {
    assert_eq!(views.len(), 6, "UltraTex paints six views");
    let size = texture.width();
    let outward = mesh.outward_sign();
    let n = texels.index.len();
    let mut total = vec![0.0f32; n];
    let mut colour = vec![[0.0f32; 3]; n];
    let mut strongest = vec![0.0f32; n];
    for (i, img) in views.iter().enumerate() {
        let view = View { image: img.clone(), cam_to_world: camera(i, DISTANCE), fov_x: fov(), name: VIEW_NAMES[i].into() };
        let (w, rgb) = view_weights(texels, &view, rig_pos, mesh.triangles, s, outward);
        for t in 0..n {
            // Squared, so a view facing the texel outweighs a grazing one by more than the ramp alone.
            let wt = w[t] * w[t];
            total[t] += wt;
            for k in 0..3 {
                colour[t][k] += wt * rgb[t][k];
            }
            strongest[t] = strongest[t].max(w[t]);
        }
    }
    let mut trust = vec![0.0f32; (size * size) as usize];
    for t in 0..n {
        if total[t] <= 0.0 {
            continue;
        }
        let b = strongest[t];
        let i = texels.index[t];
        let px = texture.get_pixel_mut(i % size, i / size);
        for k in 0..3 {
            let c = colour[t][k] / total[t];
            px.0[k] = (px.0[k] as f32 * (1.0 - b) + c * b).round().clamp(0.0, 255.0) as u8;
        }
        trust[i as usize] = b;
    }
    let reached = strongest.iter().filter(|&&b| b > 0.0).count() as f32 / n.max(1) as f32;
    let full = strongest.iter().filter(|&&b| b >= 0.99).count() as f32 / n.max(1) as f32;
    Projected { trust, reached, full }
}

/// Fill what no view painted from the nearest painted surface, for a model whose texture was a plain start colour
/// (the d3v3 Model engine's mid-grey; docs/model-and-refine.md#the-chain: "grey patches" in the blind A/B). Texels are binned into voxels
/// of 1/`FILL_VOXELS` of the model's extent, one bin per voxel and facing (the six axis directions, so the two sides
/// of a thin wall stay apart); the bins of fully painted texels hold their mean colour, which then spreads bin to
/// neighbouring bin over the surface, never between opposite facings, and is blended there ([`blend_fill`]). A texel takes its bin's colour for the part
/// no view painted (1 − trust). `start` is the texture before [`project`], `trust` what it returned.
pub fn fill_unseen(texture: &mut RgbaImage, start: &RgbaImage, mesh: &PaintMesh, rig_pos: &[DVec3], trust: &[f32]) {
    let texels = Texels::new(mesh, rig_pos, texture.width());
    fill_unseen_with_texels(texture, start, &texels, trust);
}

fn fill_unseen_with_texels(texture: &mut RgbaImage, start: &RgbaImage, texels: &Texels, trust: &[f32]) {
    use std::collections::{HashMap, VecDeque};
    let size = texture.width();
    if texels.index.is_empty() {
        return;
    }
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for p in &texels.points {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let extent = (hi - lo).max_element().max(1e-9);
    let mut cell = extent / FILL_VOXELS as f64;
    let facing = |n: DVec3| -> u8 {
        let a = n.abs();
        let k = if a.x >= a.y && a.x >= a.z {
            0
        } else if a.y >= a.z {
            1
        } else {
            2
        };
        (k * 2 + (n[k] < 0.0) as usize) as u8
    };
    let facings: Vec<u8> = texels.normals.iter().map(|&n| facing(n)).collect();
    let key = |t: usize, cell: f64| -> Bin {
        let q = ((texels.points[t] - lo) / cell).floor();
        (q.x as i32, q.y as i32, q.z as i32, facings[t])
    };
    // Bins must touch over the surface: coarser until they hold four texels on average (a small atlas).
    let mut keys: Vec<Bin> = (0..texels.index.len()).map(|t| key(t, cell)).collect();
    let mut bins: HashMap<Bin, ([f64; 3], f64)> = HashMap::new();
    loop {
        bins.clear();
        for &k in &keys {
            bins.entry(k).or_insert(([0.0; 3], 0.0));
        }
        if bins.len() * 4 <= keys.len() || cell >= extent / 16.0 {
            break;
        }
        cell *= 2.0;
        keys.clear();
        keys.extend((0..texels.index.len()).map(|t| key(t, cell)));
    }
    // painted colour per bin, and every bin the surface has
    for (t, &k) in keys.iter().enumerate() {
        let i = texels.index[t];
        let b = trust[i as usize];
        if b >= 0.99
            && let Some(e) = bins.get_mut(&k)
        {
            let px = texture.get_pixel(i % size, i / size).0;
            for c in 0..3 {
                e.0[c] += px[c] as f64;
            }
            e.1 += 1.0;
        }
    }
    let mut colour: HashMap<Bin, [f64; 3]> = HashMap::new();
    let mut queue = VecDeque::new();
    for (k, (sum, n)) in &bins {
        if *n > 0.0 {
            colour.insert(*k, sum.map(|v| v / n));
            queue.push_back(*k);
        }
    }
    if colour.is_empty() {
        return;
    }
    // spread over the surface's bins, breadth first (26 neighbours, the same or a side-on facing)
    while let Some(k) = queue.pop_front() {
        let c = colour[&k];
        for n in touching(k) {
            if bins.contains_key(&n) && !colour.contains_key(&n) {
                colour.insert(n, c);
                queue.push_back(n);
            }
        }
    }
    blend_fill(&bins.iter().filter(|(_, e)| e.1 == 0.0).map(|(k, _)| *k).collect::<Vec<_>>(), &mut colour);
    for (t, k) in keys.iter().enumerate() {
        let i = texels.index[t];
        let b = trust[i as usize];
        if b >= 0.99 {
            continue;
        }
        let Some(fill) = colour.get(k) else { continue };
        let (x, y) = (i % size, i / size);
        let old = start.get_pixel(x, y).0;
        let px = texture.get_pixel_mut(x, y);
        for c in 0..3 {
            // what project left is painted·b + start·(1 − b): swap the start for the fill
            let v = px.0[c] as f64 + (fill[c] - old[c] as f64) * (1.0 - b as f64);
            px.0[c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// A bin of [`fill_unseen`]: its voxel and its facing.
type Bin = (i32, i32, i32, u8);

/// The bins that touch `k` over the surface: 26 neighbours and its own voxel, never the opposite facing.
fn touching(k: Bin) -> impl Iterator<Item = Bin> {
    let step = -1..=1;
    step.clone()
        .flat_map(move |dx| step.clone().flat_map(move |dy| (-1..=1).map(move |dz| (dx, dy, dz))))
        .flat_map(move |(dx, dy, dz)| (0..6u8).map(move |f| (k.0 + dx, k.1 + dy, k.2 + dz, f)))
        .filter(move |n| *n != k && !(n.3 / 2 == k.3 / 2 && n.3 != k.3))
}

/// Blend the colours the `unseen` bins were given: each becomes the mean of the bins it touches, over and over, with
/// the painted ones held. Nearest colours alone met in hard, stepped edges in the middle of an unseen surface (the
/// diamonds inside the hover-scooter's leg shield; docs/model-and-refine.md#vecshape--direct3d-v3).
fn blend_fill(unseen: &[Bin], colour: &mut std::collections::HashMap<Bin, [f64; 3]>) {
    use std::collections::HashMap;
    let mut unseen: Vec<Bin> = unseen.iter().copied().filter(|k| colour.contains_key(k)).collect();
    unseen.sort_unstable();
    let mut id: HashMap<Bin, u32> = unseen.iter().enumerate().map(|(i, k)| (*k, i as u32)).collect();
    let mut value: Vec<[f64; 3]> = unseen.iter().map(|k| colour[k]).collect();
    let (mut next, mut ends) = (Vec::new(), Vec::with_capacity(unseen.len()));
    for k in &unseen {
        for n in touching(*k) {
            if let Some(c) = colour.get(&n) {
                next.push(*id.entry(n).or_insert_with(|| {
                    value.push(*c);
                    value.len() as u32 - 1
                }));
            }
        }
        ends.push(next.len());
    }
    // Gauss-Seidel, over-relaxed: smooth across the widest gaps (about a third of the model) within the rounds.
    for _ in 0..FILL_ROUNDS {
        let (mut from, mut moved) = (0, 0.0f64);
        for (i, &to) in ends.iter().enumerate() {
            let near = &next[from..to];
            from = to;
            if near.is_empty() {
                continue;
            }
            for c in 0..3 {
                let mean = near.iter().map(|&j| value[j as usize][c]).sum::<f64>() / near.len() as f64;
                let d = 1.8 * (mean - value[i][c]);
                value[i][c] = (value[i][c] + d).clamp(0.0, 255.0);
                moved = moved.max(d.abs());
            }
        }
        if moved < 0.05 {
            break;
        }
    }
    for (k, v) in unseen.iter().zip(&value) {
        colour.insert(*k, *v);
    }
}

/// The most rounds [`blend_fill`] takes.
const FILL_ROUNDS: usize = 400;

/// Voxels across the model's longest side for [`fill_unseen`] (fewer when the atlas is small).
pub const FILL_VOXELS: u32 = 256;

/// Composite on white, as UltraTex's loader does.
pub fn on_white(img: &RgbaImage) -> image::RgbImage {
    image::RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y).0;
        let a = p[3] as f32 / 255.0;
        image::Rgb([0, 1, 2].map(|k| (p[k] as f32 * a + 255.0 * (1.0 - a)).round() as u8))
    })
}

/// The reference picture UltraTex is conditioned on: a cut-out centred on a `size`² canvas, its longer side filling
/// 85 % of it (the training references are renders of the object, framed like the views).
pub fn frame_reference(cut: &RgbaImage, size: u32) -> RgbaImage {
    let (x0, y0, x1, y1) = crate::views::bbox(cut).unwrap_or((0, 0, cut.width() - 1, cut.height() - 1));
    let crop = image::imageops::crop_imm(cut, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image();
    let s = 0.85 * size as f64 / crop.width().max(crop.height()) as f64;
    let (w, h) = (((crop.width() as f64 * s).round() as u32).max(1), ((crop.height() as f64 * s).round() as u32).max(1));
    let small = image::imageops::resize(&crop, w, h, image::imageops::FilterType::Lanczos3);
    let mut out = RgbaImage::new(size, size);
    image::imageops::overlay(&mut out, &small, ((size - w) / 2) as i64, ((size - h) / 2) as i64);
    out
}

/// Texels of gutter refilled around each UV chart after painting (bilinear and mip sampling read across it).
const GUTTER_ROUNDS: u32 = 8;

/// The views of an UltraTex grid, with the model's own silhouettes as alpha (any background in the grid is ignored).
fn views_of(grid_img: &RgbaImage, masks: &[RgbaImage]) -> Vec<RgbaImage> {
    ungrid(grid_img)
        .into_iter()
        .zip(masks)
        .map(|(mut v, mask)| {
            for (p, m) in v.pixels_mut().zip(mask.pixels()) {
                p.0[3] = m.0[3];
            }
            v
        })
        .collect()
}

fn jpeg(img: RgbaImage) -> anyhow::Result<crate::glb::EmbeddedImage> {
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95).encode_image(&rgb)?;
    Ok(crate::glb::EmbeddedImage { bytes: bytes.into_inner(), mime: "image/jpeg" })
}

/// What [`texture_file`] painted: the base colour, and the metal-roughness map when a grid for it was given.
pub struct Textured {
    pub base: Projected,
    pub metal_rough: Option<Projected>,
}

/// Read the model at `src`, paint its base colour from UltraTex's albedo grid and, when given, its metal-roughness
/// map from the MR grid (3R × 2R each; glTF packing, G = roughness, B = metallic, as UltraTex predicts it). The
/// silhouettes come from the model itself; texels no view reaches keep their old values, or with `fill` (a plain
/// start texture) take the nearest painted surface's ([`fill_unseen`]); the UV gutter is refilled.
/// Geometry, UVs, the normal map and the file's `asset.extras` are kept. With `atlas`, colour and metal-roughness maps
/// smaller than that are enlarged to it first (large views carry more detail than a 2048² atlas holds).
pub fn texture_file(
    src: &std::path::Path,
    out: &std::path::Path,
    albedo_grid: &RgbaImage,
    mr_grid: Option<&RgbaImage>,
    atlas: Option<u32>,
    fill: bool,
) -> anyhow::Result<Textured> {
    let enlarge = |img: RgbaImage| match atlas {
        Some(a) if img.width() < a => image::imageops::resize(&img, a, a, image::imageops::FilterType::CatmullRom),
        _ => img,
    };
    use crate::glb::{Glb, TexturedGlb};
    let glb = Glb::read(src)?;
    let stored = glb.material_images()?;
    let m = glb.textured_mesh()?;
    anyhow::ensure!(!m.triangles.is_empty(), "{} has no triangles", src.display());
    let mut base = enlarge(m.base_color.clone().unwrap_or_else(|| RgbaImage::from_pixel(2048, 2048, Rgba([128, 128, 128, 255]))));
    anyhow::ensure!(base.width() == base.height(), "base colour must be square");
    let mesh = PaintMesh { positions: &m.positions, normals: &m.normals, uvs: &m.uvs, triangles: &m.triangles };
    let (_, rig) = Fit::positions(&mesh);
    let size = albedo_grid.width() / 3;
    anyhow::ensure!(size > 0 && albedo_grid.height() == 2 * size, "the albedo grid must be 3 × 2 square views");
    let masks = normal_views(&mesh, &rig, size, NormalColours::default());
    let low = crate::bake::LowMesh {
        positions: m.positions.clone(),
        normals: m.normals.clone(),
        uvs: m.uvs.clone(),
        triangles: m.triangles.clone(),
        tangents: vec![],
    };
    let atlas_size = base.width();
    let texels = Texels::new(&mesh, &rig, atlas_size);
    let chart_src = crate::bake::chart_map(&low, atlas_size);
    let start = fill.then(|| base.clone());
    let done = project_with_texels(&mut base, &mesh, &rig, &texels, &views_of(albedo_grid, &masks), &projection_settings());
    if let Some(start) = &start {
        fill_unseen_with_texels(&mut base, start, &texels, &done.trust);
    }
    crate::bake::refill_gutter_with_chart(&mut base, &chart_src, GUTTER_ROUNDS);

    let mut mr_done = None;
    let metal_rough = match mr_grid {
        Some(g) => {
            anyhow::ensure!(g.dimensions() == albedo_grid.dimensions(), "the metal-roughness grid must match the albedo grid");
            // Without a map the material's factors hold everywhere: start from them.
            let mut mr = enlarge(m.metal_rough.clone().unwrap_or_else(|| {
                let c = |f: f32| (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                RgbaImage::from_pixel(atlas_size, atlas_size, Rgba([255, c(stored.roughness), c(stored.metallic), 255]))
            }));
            let same_size = mr.width() == atlas_size && mr.height() == atlas_size;
            let start = fill.then(|| mr.clone());
            let d = if same_size {
                let d = project_with_texels(&mut mr, &mesh, &rig, &texels, &views_of(g, &masks), &projection_settings());
                if let Some(start) = &start {
                    fill_unseen_with_texels(&mut mr, start, &texels, &d.trust);
                }
                crate::bake::refill_gutter_with_chart(&mut mr, &chart_src, GUTTER_ROUNDS);
                d
            } else {
                let d = project(&mut mr, &mesh, &rig, &views_of(g, &masks), &projection_settings());
                if let Some(start) = &start {
                    fill_unseen(&mut mr, start, &mesh, &rig, &d.trust);
                }
                crate::bake::refill_gutter(&mut mr, &low, GUTTER_ROUNDS);
                d
            };
            mr_done = Some(d);
            Some(jpeg(mr)?)
        }
        None => stored.metal_rough,
    };
    let indices: Vec<u32> = m.triangles.iter().flatten().copied().collect();
    let mut painted = Glb::from_textured(TexturedGlb {
        name: "model",
        positions: &m.positions,
        normals: &m.normals,
        tangents: None,
        uvs: &m.uvs,
        indices: &indices,
        base_color: Some(jpeg(base)?),
        metal_rough,
        normal_map: stored.normal,
        metallic: stored.metallic,
        roughness: stored.roughness,
    });
    if let Some(extras) = glb.json["asset"].get("extras") {
        painted.json["asset"]["extras"] = extras.clone();
    }
    painted.json["asset"]["extras"]["artlab_ultratex"] = serde_json::json!({"view_px": size, "metal_rough": mr_grid.is_some()});
    painted.write(out)?;
    Ok(Textured { base: done, metal_rough: mr_done })
}

/// Pixels per FLUX.2 token side (VAE ×8, then 2 × 2 patches).
pub const TOKEN_PX: u32 = 16;

/// Which of an image's FLUX.2 tokens hold the object: UltraTex's background token dropping (docs/textures.md). Only kept
/// tokens enter the transformer. Row-major, `w × h` tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    pub w: u32,
    pub h: u32,
    pub keep: Vec<bool>,
}

impl TokenMask {
    /// Upstream's mask of one square view or reference (`dataset.py`): alpha shrunk to one value per token with
    /// PIL's bilinear filter, kept where it is above 0, then dilated by cv2's 2 × 2 kernel (which grows the mask by
    /// one token right and down).
    pub fn of_alpha(img: &RgbaImage) -> TokenMask {
        let (w, h) = (img.width() / TOKEN_PX, img.height() / TOKEN_PX);
        let alpha: Vec<u8> = img.pixels().map(|p| p.0[3]).collect();
        let small = pil_bilinear_u8(&alpha, img.width(), img.height(), w, h);
        let mut keep = vec![false; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let on = |xx: u32, yy: u32| small[(yy * w + xx) as usize] > 0;
                keep[(y * w + x) as usize] =
                    on(x, y) || (x > 0 && on(x - 1, y)) || (y > 0 && on(x, y - 1)) || (x > 0 && y > 0 && on(x - 1, y - 1));
            }
        }
        TokenMask { w, h, keep }
    }

    /// The mask of a 3 × 2 view grid, made per view as upstream does and placed like [`grid`].
    pub fn of_views(views: &[RgbaImage]) -> TokenMask {
        assert_eq!(views.len(), 6, "a grid needs six views");
        let parts: Vec<TokenMask> = views.iter().map(TokenMask::of_alpha).collect();
        let r = parts[0].w;
        let (w, h) = (3 * r, 2 * r);
        let mut keep = vec![false; (w * h) as usize];
        for (m, &(c, row)) in parts.iter().zip(&CELL) {
            assert_eq!((m.w, m.h), (r, r), "the views must be squares of one size");
            for y in 0..r {
                for x in 0..r {
                    keep[((row * r + y) * w + c * r + x) as usize] = m.keep[(y * r + x) as usize];
                }
            }
        }
        TokenMask { w, h, keep }
    }

    pub fn kept(&self) -> usize {
        self.keep.iter().filter(|&&k| k).count()
    }

    /// One pixel a token, white = kept (`ultratex.dgl` reads the target's).
    pub fn picture(&self) -> image::GrayImage {
        image::GrayImage::from_raw(self.w, self.h, self.keep.iter().map(|&k| if k { 255 } else { 0 }).collect()).expect("one value a token")
    }

    /// The file artlab's sd.cpp patch reads from `SD_TOKEN_MASKS` (`artlab-engines/patches/sd-token-drop.patch`):
    /// one mask per image the transformer sees, the target first, then each reference.
    pub fn file_text(parts: &[&TokenMask]) -> String {
        let mut s = String::from("sd-token-masks\n");
        for m in parts {
            s.push_str(&format!("{} {}\n", m.w, m.h));
            for row in m.keep.chunks(m.w as usize) {
                s.extend(row.iter().map(|&k| if k { '1' } else { '0' }));
                s.push('\n');
            }
        }
        s
    }
}

/// PIL's `Image.resize(…, BILINEAR)` of an 8-bit channel when shrinking: a triangle filter as wide as the scale,
/// horizontal pass first, each pass rounded to 8 bits.
fn pil_bilinear_u8(src: &[u8], w: u32, h: u32, ow: u32, oh: u32) -> Vec<u8> {
    fn coeffs(inp: u32, out: u32) -> Vec<(usize, Vec<f64>)> {
        let scale = inp as f64 / out as f64;
        let fs = scale.max(1.0);
        let support = fs;
        (0..out)
            .map(|o| {
                let centre = (o as f64 + 0.5) * scale;
                let lo = ((centre - support + 0.5) as i64).max(0) as usize;
                let hi = ((centre + support + 0.5) as i64).min(inp as i64) as usize;
                let mut k: Vec<f64> = (lo..hi).map(|x| (1.0 - ((x as f64 - centre + 0.5) / fs).abs()).max(0.0)).collect();
                let sum: f64 = k.iter().sum();
                if sum > 0.0 {
                    k.iter_mut().for_each(|v| *v /= sum);
                }
                (lo, k)
            })
            .collect()
    }
    let round8 = |v: f64| (v + 0.5).floor().clamp(0.0, 255.0) as u8;
    let (cx, cy) = (coeffs(w, ow), coeffs(h, oh));
    let mut mid = vec![0u8; (ow * h) as usize];
    for y in 0..h as usize {
        for (x, (lo, k)) in cx.iter().enumerate() {
            let v: f64 = k.iter().enumerate().map(|(i, c)| c * src[y * w as usize + lo + i] as f64).sum();
            mid[y * ow as usize + x] = round8(v);
        }
    }
    let mut out = vec![0u8; (ow * oh) as usize];
    for (y, (lo, k)) in cy.iter().enumerate() {
        for x in 0..ow as usize {
            let v: f64 = k.iter().enumerate().map(|(i, c)| c * mid[(lo + i) * ow as usize + x] as f64).sum();
            out[y * ow as usize + x] = round8(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unseen_texels_take_the_nearest_paint() {
        // A flat square, its UVs the whole atlas: the left half painted red (trusted), the right half still the grey
        // start, unseen. After the fill the right half is red too.
        let positions: Vec<[f32; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; 4];
        let uvs: Vec<[f32; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let triangles = [[0u32, 1, 2], [0, 2, 3]];
        let mesh = PaintMesh { positions: &positions, normals: &normals, uvs: &uvs, triangles: &triangles };
        let rig: Vec<DVec3> = positions.iter().map(|&p| to_view_space(p, 1.0)).collect();
        let n = 64u32;
        let start = RgbaImage::from_pixel(n, n, Rgba([128, 128, 128, 255]));
        let mut tex = start.clone();
        let mut trust = vec![0.0f32; (n * n) as usize];
        for y in 0..n {
            for x in 0..n / 2 {
                tex.put_pixel(x, y, Rgba([200, 20, 20, 255]));
                trust[(y * n + x) as usize] = 1.0;
            }
        }
        fill_unseen(&mut tex, &start, &mesh, &rig, &trust);
        let p = tex.get_pixel(n - 3, n / 2).0;
        assert!(p[0] > 190 && p[1] < 30 && p[2] < 30, "{p:?}");
    }

    #[test]
    fn unseen_texels_between_two_paints_blend() {
        // Red on the left quarter, blue on the right one: nearest colours alone would meet in a hard edge half-way.
        let positions: Vec<[f32; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; 4];
        let uvs: Vec<[f32; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let triangles = [[0u32, 1, 2], [0, 2, 3]];
        let mesh = PaintMesh { positions: &positions, normals: &normals, uvs: &uvs, triangles: &triangles };
        let rig: Vec<DVec3> = positions.iter().map(|&p| to_view_space(p, 1.0)).collect();
        let n = 128u32;
        let start = RgbaImage::from_pixel(n, n, Rgba([128, 128, 128, 255]));
        let mut tex = start.clone();
        let mut trust = vec![0.0f32; (n * n) as usize];
        for y in 0..n {
            for x in (0..n / 4).chain(3 * n / 4..n) {
                tex.put_pixel(x, y, if x < n / 2 { Rgba([200, 0, 0, 255]) } else { Rgba([0, 0, 200, 255]) });
                trust[(y * n + x) as usize] = 1.0;
            }
        }
        fill_unseen(&mut tex, &start, &mesh, &rig, &trust);
        let red = |x: u32| tex.get_pixel(x, n / 2).0[0] as i32;
        assert!((80..=120).contains(&red(n / 2)), "half-way: {}", red(n / 2));
        let step = (n / 4..3 * n / 4).map(|x| (red(x) - red(x - 1)).abs()).max().unwrap();
        assert!(step <= 20, "the largest step: {step}");
    }

    #[test]
    fn token_masks_follow_upstream() {
        // One opaque pixel in the middle of token (3, 2) of a 128² view (8 × 8 tokens).
        let mut img = RgbaImage::new(128, 128);
        img.put_pixel(3 * 16 + 8, 2 * 16 + 8, Rgba([0, 0, 0, 255]));
        let m = TokenMask::of_alpha(&img);
        assert_eq!((m.w, m.h), (8, 8));
        let on: Vec<(u32, u32)> = (0..64).filter(|i| m.keep[*i as usize]).map(|i| (i % 8, i / 8)).collect();
        // The token itself, then cv2's 2 × 2 dilation grows it right and down.
        assert_eq!(on, vec![(3, 2), (4, 2), (3, 3), (4, 3)]);
        // A solid block keeps its tokens, the filter's reach (half a token) and the dilation.
        let block =
            RgbaImage::from_fn(128, 128, |x, y| Rgba([0, 0, 0, if (32..64).contains(&x) && (32..64).contains(&y) { 255 } else { 0 }]));
        let m = TokenMask::of_alpha(&block);
        let row: Vec<bool> = (0..8).map(|x| m.keep[(3 * 8 + x) as usize]).collect();
        assert_eq!(row, vec![false, true, true, true, true, true, false, false]);
        // The grid mask puts view 3 in the top-right cell.
        let mut views: Vec<RgbaImage> = (0..6).map(|_| RgbaImage::new(64, 64)).collect();
        views[3] = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 0, 255]));
        let g = TokenMask::of_views(&views);
        assert_eq!((g.w, g.h, g.kept()), (12, 8, 16));
        assert!(g.keep[(0 * 12 + 8) as usize] && !g.keep[(4 * 12 + 8) as usize]);
    }

    #[test]
    fn cameras_are_rotations_looking_at_the_centre() {
        for i in 0..6 {
            let m = camera(i, 2.0);
            let (x, y, z) = (m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate());
            assert!((x.cross(y) - z).length() < 1e-12, "view {i} is right-handed");
            let pos = m.w_axis.truncate();
            // The camera looks down −z, at the origin.
            assert!(((-z) - (-pos).normalize()).length() < 1e-12, "view {i} looks at the centre");
        }
        assert!((fov().to_degrees() - 35.49).abs() < 0.01);
    }

    #[test]
    fn grid_round_trips() {
        let views: Vec<RgbaImage> = (0..6u8).map(|i| RgbaImage::from_pixel(4, 4, Rgba([i, 0, 0, 255]))).collect();
        let g = grid(&views);
        assert_eq!(g.dimensions(), (12, 8));
        // Row 1: views 0, 1, 3; row 2: views 2, 4, 5.
        assert_eq!(g.get_pixel(9, 1).0[0], 3);
        assert_eq!(g.get_pixel(1, 5).0[0], 2);
        assert_eq!(ungrid(&g), views);
    }

    /// A unit cube with one UV chart per face (2 × 3 cells of the atlas).
    fn cube() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<[u32; 3]>) {
        let (mut p, mut n, mut uv, mut t) = (vec![], vec![], vec![], vec![]);
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for (f, (nn, a, b)) in faces.iter().enumerate() {
            let base = p.len() as u32;
            let (cu, cv) = ((f % 3) as f32 / 3.0, (f / 3) as f32 / 2.0);
            for (s, r) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                p.push(std::array::from_fn(|k| nn[k] * 0.5 + a[k] * 0.5 * s + b[k] * 0.5 * r));
                n.push(*nn);
                uv.push([cu + (s * 0.45 + 0.5) / 3.0, cv + (r * 0.45 + 0.5) / 2.0]);
            }
            t.push([base, base + 1, base + 2]);
            t.push([base, base + 2, base + 3]);
        }
        (p, n, uv, t)
    }

    #[test]
    fn normal_maps_point_at_their_cameras() {
        let (p, n, uv, t) = cube();
        let mesh = PaintMesh { positions: &p, normals: &n, uvs: &uv, triangles: &t };
        let (_, rig) = Fit::positions(&mesh);
        assert!((reach(rig.iter().copied()) - FILL).abs() < 1e-3);
        let maps = normal_views(&mesh, &rig, 64, NormalColours::Rig);
        for (i, m) in maps.iter().enumerate() {
            let c = m.get_pixel(32, 32).0;
            assert_eq!(c[3], 255, "view {i} sees the cube");
            let normal = DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64) / 127.5 - DVec3::ONE;
            let to_cam = camera(i, DISTANCE).w_axis.truncate().normalize();
            assert!(normal.dot(to_cam) > 0.98, "view {i}: {normal:?} vs {to_cam:?}");
        }
    }

    #[test]
    fn projection_round_trips_the_model_s_own_paint() {
        let (p, n, uv, t) = cube();
        let mesh = PaintMesh { positions: &p, normals: &n, uvs: &uv, triangles: &t };
        let (_, rig) = Fit::positions(&mesh);
        // One flat colour per face.
        let size = 96;
        let colours = [[200, 30, 30], [30, 200, 30], [30, 30, 200], [200, 200, 30], [30, 200, 200], [200, 30, 200]];
        let original = RgbaImage::from_fn(size, size, |x, y| {
            let f = (x * 3 / size + 3 * (y * 2 / size)) as usize;
            let c = colours[f];
            Rgba([c[0], c[1], c[2], 255])
        });
        let views = colour_views(&mesh, &rig, &original, 256);
        let mut texture = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 255]));
        let done = project(&mut texture, &mesh, &rig, &views, &projection_settings());
        assert!(done.reached > 0.99, "every texel of a cube is seen: {}", done.reached);
        // Texels well inside each chart get their face's colour back.
        for f in 0..6u32 {
            let (cx, cy) = ((f % 3) * size / 3 + size / 6, (f / 3) * size / 2 + size / 4);
            let got = texture.get_pixel(cx, cy).0;
            let want = colours[f as usize];
            for k in 0..3 {
                assert!((got[k] as i32 - want[k] as i32).abs() <= 2, "face {f}: {got:?} vs {want:?}");
            }
        }
    }
}
