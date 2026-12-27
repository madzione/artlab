//! LATO.2 (docs/game-ready.md#triangles-with-lato2): what its engine needs from a mesh, prepared the way upstream's `VoxelVertexDataset`
//! does it (`dataset/utils.py` at `650b48f`): the mesh is centred on its bounding box and divided by its largest extent
//! (so it fits `[-0.5, 0.5]`), its vertices are clustered on a 1024³ grid (one vertex per occupied cell, at the
//! cells' mean), and the 64³ voxels its surface passes through are the scaffold V-Flow places vertices on.
use std::collections::{BTreeSet, HashMap};

use crate::mesh::{V3, cross, dot, sub};

/// V-VAE's output grid (`resolution` in `vvae.pt`): vertex positions are cells of this grid plus a sub-cell offset.
pub const RES: i32 = 1024;
/// V-Flow's scaffold grid (`min_resolution` in `vvae.pt`, `resolution` in `voxel_encoder.pt`).
pub const MIN_RES: i32 = 64;

/// A mesh in LATO.2's frame and grids.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Bounding-box centre and largest extent of the input: `p_lato = (p - center) / extent`.
    pub center: [f64; 3],
    pub extent: f64,
    /// Clustered vertices as cells of the 1024³ grid, and the faces between them (degenerate ones dropped).
    pub cells: Vec<[i32; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// The 64³ voxels the clustered surface passes through, sorted by `x·64² + y·64 + z`.
    pub active: Vec<[i32; 3]>,
}

impl Prepared {
    /// A point of LATO.2's frame (`[-0.5, 0.5]`) back in the input's frame.
    pub fn to_input(&self, p: [f64; 3]) -> V3 {
        std::array::from_fn(|k| (p[k] * self.extent + self.center[k]) as f32)
    }
}

/// `quantize_mesh_clustering` + `dedup_quantized_mesh` + `extract_active_voxels(…, 64)`.
pub fn prepare(positions: &[V3], triangles: &[[u32; 3]]) -> Option<Prepared> {
    if positions.is_empty() || triangles.is_empty() {
        return None;
    }
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] as f64);
            hi[k] = hi[k].max(p[k] as f64);
        }
    }
    let center: [f64; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max).max(1e-7);
    let res = RES as f64;
    let cell_of = |q: f64| (q * res).floor().clamp(0.0, res - 1.0) as i32;

    // One cluster per occupied 1024³ cell. The cluster mean lies in its cell, so upstream's second floor of the mean
    // gives the same cell back.
    let mut cluster: HashMap<[i32; 3], u32> = HashMap::new();
    let mut cells = Vec::new();
    let remap: Vec<u32> = positions
        .iter()
        .map(|p| {
            let c: [i32; 3] = std::array::from_fn(|k| cell_of((p[k] as f64 - center[k]) / extent + 0.5));
            *cluster.entry(c).or_insert_with(|| {
                cells.push(c);
                cells.len() as u32 - 1
            })
        })
        .collect();

    // Degenerate faces (two corners in one cell, or zero area on the integer grid) and repeats are dropped, then
    // unused cells (trimesh's nondegenerate_faces / unique_faces / remove_unreferenced_vertices).
    let mut seen = BTreeSet::new();
    let mut faces = Vec::new();
    for t in triangles {
        let f = t.map(|i| remap[i as usize]);
        if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
            continue;
        }
        let [a, b, c] = f.map(|i| cells[i as usize].map(|x| x as f32));
        let n = cross(sub(b, a), sub(c, a));
        if dot(n, n) == 0.0 {
            continue;
        }
        let mut key = f;
        key.sort_unstable();
        if seen.insert(key) {
            faces.push(f);
        }
    }
    if faces.is_empty() {
        return None;
    }
    let mut used = vec![u32::MAX; cells.len()];
    let mut kept = Vec::new();
    for f in &mut faces {
        for i in f.iter_mut() {
            if used[*i as usize] == u32::MAX {
                used[*i as usize] = kept.len() as u32;
                kept.push(cells[*i as usize]);
            }
            *i = used[*i as usize];
        }
    }
    let cells = kept;

    // The scaffold comes from the clustered mesh at `cell / 1023 - 0.5`, shrunk by 0.99999 (upstream divides by
    // `res - 1` here, unlike everywhere else).
    let pos: Vec<V3> = cells.iter().map(|c| c.map(|x| ((x as f64 / (res - 1.0) - 0.5) * 0.99999) as f32)).collect();
    let active = active_voxels(&pos, &faces, MIN_RES);
    Some(Prepared { center, extent, cells, faces, active })
}

fn axis_overlaps(v: &[V3; 3], a: V3) -> bool {
    let p = [dot(v[0], a), dot(v[1], a), dot(v[2], a)];
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    let r = 0.5 * (a[0].abs() + a[1].abs() + a[2].abs());
    lo <= r && hi >= -r
}

/// Akenine-Möller triangle / box test against the unit voxel centred at the origin (`v` already relative to it).
fn tri_box(v: &[V3; 3]) -> bool {
    for k in 0..3 {
        if v[0][k].min(v[1][k]).min(v[2][k]) > 0.5 || v[0][k].max(v[1][k]).max(v[2][k]) < -0.5 {
            return false;
        }
    }
    let e = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
    for ei in e {
        for k in 0..3 {
            let mut u = [0.0; 3];
            u[k] = 1.0;
            if !axis_overlaps(v, cross(u, ei)) {
                return false;
            }
        }
    }
    let n = cross(e[0], e[1]);
    let d = dot(n, v[0]);
    d.abs() <= 0.5 * (n[0].abs() + n[1].abs() + n[2].abs())
}

/// The cells of a `res`³ grid over `[-0.5, 0.5]³` that the triangles pass through, sorted by `x·res² + y·res + z`
/// (o-voxel's `mesh_to_flexible_dual_grid` coordinates, which `extract_active_voxels` keeps).
pub fn active_voxels(pos: &[V3], tris: &[[u32; 3]], res: i32) -> Vec<[i32; 3]> {
    if res <= 0 {
        return Vec::new();
    }
    let r = res as f32;
    let ru = res as usize;
    if ru <= 128 {
        let total = ru * ru * ru;
        let mut bits = vec![0u64; total.div_ceil(64)];
        for t in tris {
            let v: [V3; 3] = std::array::from_fn(|i| pos[t[i] as usize].map(|x| (x + 0.5) * r));
            let mut a = [0i32; 3];
            let mut b = [0i32; 3];
            for k in 0..3 {
                a[k] = (v[0][k].min(v[1][k]).min(v[2][k]).floor() as i32).clamp(0, res - 1);
                b[k] = (v[0][k].max(v[1][k]).max(v[2][k]).floor() as i32).clamp(0, res - 1);
            }
            for x in a[0]..=b[0] {
                let xb = (x as usize) * ru * ru;
                for y in a[1]..=b[1] {
                    let yb = xb + (y as usize) * ru;
                    for z in a[2]..=b[2] {
                        let idx = yb + (z as usize);
                        if (bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                            continue;
                        }
                        let c = [x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5];
                        if tri_box(&[sub(v[0], c), sub(v[1], c), sub(v[2], c)]) {
                            bits[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        for (wi, &word) in bits.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = (wi << 6) + tz;
                let z = (idx % ru) as i32;
                let y = ((idx / ru) % ru) as i32;
                let x = (idx / (ru * ru)) as i32;
                out.push([x, y, z]);
                w &= w - 1;
            }
        }
        return out;
    }
    let mut out = BTreeSet::new();
    for t in tris {
        let v: [V3; 3] = std::array::from_fn(|i| pos[t[i] as usize].map(|x| (x + 0.5) * r));
        let mut a = [0i32; 3];
        let mut b = [0i32; 3];
        for k in 0..3 {
            a[k] = (v[0][k].min(v[1][k]).min(v[2][k]).floor() as i32).clamp(0, res - 1);
            b[k] = (v[0][k].max(v[1][k]).max(v[2][k]).floor() as i32).clamp(0, res - 1);
        }
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    let c = [x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5];
                    if tri_box(&[sub(v[0], c), sub(v[1], c), sub(v[2], c)]) {
                        out.insert([x, y, z]);
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

// ------------------------------------------------------------------------------------------------ conditioning view

/// Side of the conditioning picture (V-Flow's `image_resolution`).
pub const IMAGE: u32 = 518;

/// Upstream's `WhiteModelRenderer` view (Open3D/Filament): the clustered mesh, grey `(0.78, 0.78, 0.82)` on black,
/// smooth vertex normals, a sun from above plus ambient light, 50° vertical field of view at distance 1.8 around the
/// bounding-box centre, azimuth 45° and elevation 30° with y up; then cropped to the object (square, 1.2× its larger
/// side) and scaled back to 518². The lighting is a fit to the demo Space's conditioning picture (docs/game-ready.md#triangles-with-lato2).
pub fn condition_render(p: &Prepared) -> image::RgbImage {
    let g = condition_geometry(p);
    crop_to_object(&shade(&g, &LIGHT), &g)
}

/// Per pixel of the 518² view before the crop: the surface normal (turned towards the camera), the direction to the
/// camera, and how much of the sun reaches it (0..1, filtered shadow map).
pub struct ViewGeometry {
    pub normal: Vec<Option<glam::DVec3>>,
    pub to_eye: Vec<glam::DVec3>,
    pub sunlit: Vec<f64>,
}

/// The light directions [`condition_render`] uses: upstream's sun travels along `normalize(0.35, -1, 0.35)`.
pub fn to_sun() -> glam::DVec3 {
    -glam::DVec3::new(0.35, -1.0, 0.35).normalize()
}

pub fn condition_geometry(p: &Prepared) -> ViewGeometry {
    let pos: Vec<glam::DVec3> =
        p.cells.iter().map(|c| glam::DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64) / RES as f64 - glam::DVec3::splat(0.5)).collect();
    let mut normal = vec![glam::DVec3::ZERO; pos.len()];
    for f in &p.faces {
        let [a, b, c] = f.map(|i| pos[i as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        for &i in f {
            normal[i as usize] += n;
        }
    }
    for n in &mut normal {
        *n = n.normalize_or_zero();
    }
    let (lo, hi) = pos.iter().fold((glam::DVec3::MAX, glam::DVec3::MIN), |(lo, hi), q| (lo.min(*q), hi.max(*q)));
    let center = 0.5 * (lo + hi);
    let (az, el) = (45f64.to_radians(), 30f64.to_radians());
    let eye = center + 1.8 * glam::DVec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
    let fwd = (center - eye).normalize();
    let right = fwd.cross(glam::DVec3::Y).normalize();
    let up = right.cross(fwd);
    let focal = 1.0 / (25f64.to_radians()).tan();
    let s = IMAGE as f64;
    let project = |q: glam::DVec3| -> ([f64; 2], f64) {
        let d = q - eye;
        let z = d.dot(fwd);
        ([(d.dot(right) / z * focal + 1.0) * 0.5 * s, (1.0 - d.dot(up) / z * focal) * 0.5 * s], z)
    };
    let view = crate::pixel_match::rasterize(
        p.faces.len(),
        |t| {
            let c = p.faces[t].map(|i| project(pos[i as usize]));
            ([c[0].0, c[1].0, c[2].0], [c[0].1, c[1].1, c[2].1])
        },
        IMAGE,
        IMAGE,
    );
    // Shadow map along the sun.
    let sun = -to_sun();
    let su = sun.cross(glam::DVec3::Z).normalize();
    let sv = su.cross(sun);
    const SM: u32 = 1024;
    let light_xy = |q: glam::DVec3| -> [f64; 2] { [(q.dot(su) + 1.0) * 0.5 * SM as f64, (q.dot(sv) + 1.0) * 0.5 * SM as f64] };
    let shadow = crate::pixel_match::rasterize(
        p.faces.len(),
        |t| {
            let f = p.faces[t].map(|i| pos[i as usize]);
            ([light_xy(f[0]), light_xy(f[1]), light_xy(f[2])], [f[0].dot(sun), f[1].dot(sun), f[2].dot(sun)])
        },
        SM,
        SM,
    );
    let n = (IMAGE * IMAGE) as usize;
    let mut g = ViewGeometry { normal: vec![None; n], to_eye: vec![glam::DVec3::ZERO; n], sunlit: vec![0.0; n] };
    for i in 0..n {
        if !view.seen(i) {
            continue;
        }
        let f = p.faces[view.face[i] as usize];
        let b = view.bary[i];
        let q = (0..3).map(|k| pos[f[k] as usize] * b[k] as f64).sum::<glam::DVec3>();
        let mut nn = (0..3).map(|k| normal[f[k] as usize] * b[k] as f64).sum::<glam::DVec3>().normalize_or_zero();
        let e = (eye - q).normalize();
        if nn.dot(e) < 0.0 {
            nn = -nn; // the back of an open surface
        }
        let [lx, ly] = light_xy(q);
        // 3x3 percentage-closer filtering with a slope-scaled bias against acne.
        let bias = (6.0 + 12.0 * (1.0 - nn.dot(-sun).abs())) / SM as f64;
        let mut lit = 0.0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let sx = (lx.floor() as i64 + dx).clamp(0, SM as i64 - 1) as u32;
                let sy = (ly.floor() as i64 + dy).clamp(0, SM as i64 - 1) as u32;
                let k = (sy * SM + sx) as usize;
                if !shadow.seen(k) || q.dot(sun) <= shadow.depth[k] as f64 + bias {
                    lit += 1.0 / 9.0;
                }
            }
        }
        g.normal[i] = Some(nn);
        g.to_eye[i] = e;
        g.sunlit[i] = lit;
    }
    g
}

/// Linear light per unit albedo: `ambient + sun·max(0, n·l)·(lit) + sky·n_y + facing·(n·v)`.
#[derive(Debug, Clone, Copy)]
pub struct Light {
    pub ambient: f64,
    pub sun: f64,
    pub sky: f64,
    pub facing: f64,
    pub shadows: bool,
}

/// Fitted to the demo Space's conditioning picture of LATO.2's crocodile (docs/game-ready.md#triangles-with-lato2).
pub const LIGHT: Light = Light { ambient: 0.175, sun: 0.408, sky: 0.132, facing: 0.116, shadows: true };

/// The light terms of one pixel, in [`Light`]'s order (ambient, sun, sky, facing).
pub fn light_terms(g: &ViewGeometry, i: usize, shadows: bool) -> Option<[f64; 4]> {
    let n = g.normal[i]?;
    let lit = if shadows { g.sunlit[i] } else { 1.0 };
    Some([1.0, n.dot(to_sun()).max(0.0) * lit, n.y, n.dot(g.to_eye[i])])
}

pub fn shade(g: &ViewGeometry, l: &Light) -> image::RgbImage {
    let albedo = [0.78, 0.78, 0.82];
    let mut img = image::RgbImage::new(IMAGE, IMAGE);
    for (i, px) in img.pixels_mut().enumerate() {
        let Some(t) = light_terms(g, i, l.shadows) else { continue };
        let e = l.ambient * t[0] + l.sun * t[1] + l.sky * t[2] + l.facing * t[3];
        for (c, a) in albedo.iter().enumerate() {
            px[c] = (srgb(a * e) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    img
}

/// `_crop_resize_to_object`'s square: the top-left corner and side, in pixels of the 518² view.
pub fn crop_box(g: &ViewGeometry) -> Option<(i64, i64, i64)> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (i, n) in g.normal.iter().enumerate() {
        if n.is_some() {
            let (x, y) = (i as u32 % IMAGE, i as u32 / IMAGE);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    if x0 > x1 {
        return None;
    }
    let (cx, cy) = ((x0 + x1) as f64 / 2.0, (y0 + y1) as f64 / 2.0);
    let size = (((x1 - x0).max(y1 - y0)) as f64 * 1.2).floor().max(1.0) as i64;
    let half = size / 2;
    Some(((cx - half as f64).round() as i64, (cy - half as f64).round() as i64, size))
}

/// A black square canvas of 1.2× the object's larger side around its centre, scaled to 518² (Lanczos, as PIL).
pub fn crop_to_object(img: &image::RgbImage, g: &ViewGeometry) -> image::RgbImage {
    let Some((bx, by, size)) = crop_box(g) else { return img.clone() };
    let mut canvas = image::RgbImage::new(size as u32, size as u32);
    for y in 0..size {
        for x in 0..size {
            let (sx, sy) = (bx + x, by + y);
            if sx >= 0 && sy >= 0 && sx < IMAGE as i64 && sy < IMAGE as i64 {
                canvas.put_pixel(x as u32, y as u32, *img.get_pixel(sx as u32, sy as u32));
            }
        }
    }
    image::imageops::resize(&canvas, IMAGE, IMAGE, image::imageops::FilterType::Lanczos3)
}

pub fn srgb(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

pub fn srgb_to_linear(s: f64) -> f64 {
    if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

// ------------------------------------------------------------------------------------------------ engine files

/// The engine's input (`lato2-cli --input`): "LT2I", version 1, the active voxels and the conditioning picture.
pub fn write_request(path: &std::path::Path, p: &Prepared, image: &image::RgbImage) -> std::io::Result<()> {
    use std::io::Write;
    assert_eq!(image.dimensions(), (IMAGE, IMAGE));
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(b"LT2I")?;
    for v in [1u32, p.active.len() as u32, IMAGE] {
        w.write_all(&v.to_le_bytes())?;
    }
    for c in &p.active {
        for x in c {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.write_all(image.as_raw())?;
    w.flush()
}

/// What the engine generated (`lato2-cli --out`).
#[derive(Debug, Clone, Default)]
pub struct Generated {
    pub cells: Vec<[i32; 3]>,
    pub offsets: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
}

pub fn read_result(path: &std::path::Path) -> anyhow::Result<Generated> {
    let b = std::fs::read(path)?;
    anyhow::ensure!(b.len() >= 16 && &b[..4] == b"LT2O", "{} is not a lato2 result", path.display());
    let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    anyhow::ensure!(u(4) == 1, "lato2 result version {}", u(4));
    let (nv, ne) = (u(8) as usize, u(12) as usize);
    anyhow::ensure!(b.len() == 16 + nv * 24 + ne * 8, "{}: wrong length", path.display());
    let mut g = Generated::default();
    let mut at = 16;
    for _ in 0..nv {
        g.cells.push(std::array::from_fn(|k| u(at + 4 * k) as i32));
        at += 12;
    }
    for _ in 0..nv {
        g.offsets.push(std::array::from_fn(|k| f32::from_bits(u(at + 4 * k))));
        at += 12;
    }
    for _ in 0..ne {
        let e = [u(at), u(at + 4)];
        anyhow::ensure!((e[0] as usize) < nv && (e[1] as usize) < nv, "edge {e:?} out of range");
        g.edges.push(e);
        at += 8;
    }
    Ok(g)
}

/// The generated mesh in the input's frame: positions (cell + offset, back through [`Prepared::to_input`]) and faces
/// (with upstream's default ring filling up to 12 edges), wound consistently ([`orient`]).
pub fn to_mesh(p: &Prepared, g: &Generated) -> (Vec<V3>, Vec<[u32; 3]>) {
    let pos: Vec<V3> = g.cells.iter().zip(&g.offsets).map(|(c, o)| p.to_input(vertex_position(*c, *o))).collect();
    let mut faces = faces_from_edges(&g.edges, &g.cells, true, 12);
    orient(&pos, &mut faces);
    (pos, faces)
}

/// Consistent winding for the 3-cliques (which come as `u < v < w`, in no particular direction): a walk over each
/// connected piece turns every face so that neighbours run their shared edge in opposite directions, then a piece
/// whose signed volume is negative is turned inside out. Faces on non-manifold edges keep the first direction the
/// walk gave them.
pub fn orient(pos: &[V3], faces: &mut [[u32; 3]]) {
    let mut by_edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        for k in 0..3 {
            by_edge.entry(edge_key(f[k], f[(k + 1) % 3])).or_default().push(i);
        }
    }
    // Does face `f` run the edge a→b (true) or b→a?
    let runs = |f: &[u32; 3], a: u32, b: u32| (0..3).any(|k| f[k] == a && f[(k + 1) % 3] == b);
    let mut done = vec![false; faces.len()];
    for seed in 0..faces.len() {
        if done[seed] {
            continue;
        }
        done[seed] = true;
        let mut piece = vec![seed];
        let mut at = 0;
        while at < piece.len() {
            let i = piece[at];
            at += 1;
            let f = faces[i];
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                for &j in &by_edge[&edge_key(a, b)] {
                    if done[j] {
                        continue;
                    }
                    done[j] = true;
                    if runs(&faces[j], a, b) {
                        faces[j].swap(1, 2);
                    }
                    piece.push(j);
                }
            }
        }
        let volume: f64 = piece
            .iter()
            .map(|&i| {
                let [a, b, c] = faces[i].map(|v| pos[v as usize].map(|x| x as f64));
                a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum();
        if volume < 0.0 {
            for &i in &piece {
                faces[i].swap(1, 2);
            }
        }
    }
}

/// [`orient`], then open up the spots it can't fit: where two faces still run an edge the same way (a twisted strip,
/// a Möbius-like patch), all but the first are dropped, and the rest is wound again. Returns the faces dropped; the
/// holes they leave are simple and can be filled.
pub fn untwist(pos: &[V3], faces: &mut Vec<[u32; 3]>) -> usize {
    let before = faces.len();
    for _ in 0..4 {
        orient(pos, faces);
        let mut seen = std::collections::HashSet::new();
        let n = faces.len();
        faces.retain(|f| {
            (0..3).all(|k| !seen.contains(&(f[k], f[(k + 1) % 3]))) && {
                for k in 0..3 {
                    seen.insert((f[k], f[(k + 1) % 3]));
                }
                true
            }
        });
        if faces.len() == n {
            break;
        }
    }
    before - faces.len()
}

/// A generated vertex in LATO.2's frame: its 1024³ cell plus the offset head's output in half-cells. This is the
/// training target's definition, `(cell + 0.5) / 1024 + offset / 2048 − 0.5`; upstream's export leaves out the
/// half-cell (docs/game-ready.md#triangles-with-lato2), 1/2048 of the object.
pub fn vertex_position(cell: [i32; 3], offset: [f32; 3]) -> [f64; 3] {
    let r = RES as f64;
    std::array::from_fn(|k| (cell[k] as f64 + 0.5) / r + offset[k] as f64 / (2.0 * r) - 0.5)
}

/// T-VAE's edges → triangles (`edges_to_faces` in upstream's `utils/inference.py`): every triangle of the edge graph
/// is a face, `[u, v, w]` with `u < v < w`. With `fill_rings`, chordless rings of 4..=`max_ring` open edges are then
/// closed (`triangulate_open_rings`). `cells` are the vertices' 1024³ cells, which the fill measures areas on.
pub fn faces_from_edges(edges: &[[u32; 2]], cells: &[[i32; 3]], fill_rings: bool, max_ring: usize) -> Vec<[u32; 3]> {
    let n = cells.len();
    let mut nbr: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    for &[u, v] in edges {
        if u != v {
            nbr[u as usize].insert(v);
            nbr[v as usize].insert(u);
        }
    }
    let mut faces = Vec::new();
    for &[a, b] in edges {
        let (u, v) = (a.min(b), a.max(b));
        if u == v {
            continue;
        }
        for &w in nbr[u as usize].intersection(&nbr[v as usize]) {
            if w > v {
                faces.push([u, v, w]);
            }
        }
    }
    if fill_rings {
        let fill = fill_open_rings(&mut nbr, &faces, cells, max_ring);
        faces.extend(fill);
    }
    faces
}

fn edge_key(x: u32, y: u32) -> (u32, u32) {
    if x < y { (x, y) } else { (y, x) }
}

/// `triangulate_open_rings`: open edges are edges with fewer than two faces (boundary edges and face-less wire
/// edges). Rings are filled smallest first, and face counts are updated after every fill so no edge closes twice.
fn fill_open_rings(nbr: &mut [BTreeSet<u32>], faces: &[[u32; 3]], cells: &[[i32; 3]], max_ring: usize) -> Vec<[u32; 3]> {
    let n = nbr.len();
    if n < 4 || max_ring < 4 {
        return vec![];
    }
    let mut count: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces {
        for (x, y) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            *count.entry(edge_key(x, y)).or_default() += 1;
        }
    }
    let mut open_nbr: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let mut open_edges = Vec::new();
    for u in 0..n as u32 {
        for &v in &nbr[u as usize] {
            if v > u && count.get(&(u, v)).copied().unwrap_or(0) < 2 {
                open_edges.push((u, v));
                open_nbr[u as usize].insert(v);
                open_nbr[v as usize].insert(u);
            }
        }
    }
    let mut out = Vec::new();
    for size in 4..=max_ring {
        for &(u, v) in &open_edges {
            // A face-less edge can border two rings, hence the loop.
            while count.get(&(u, v)).copied().unwrap_or(0) < 2 {
                let Some(ring) = shortest_open_ring(u, v, &open_nbr, nbr, size) else { break };
                if !is_chordless(&ring, nbr) {
                    break;
                }
                for tri in min_area_triangulation(&ring, cells) {
                    out.push(tri);
                    for (x, y) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        let c = count.entry(edge_key(x, y)).or_default();
                        *c += 1;
                        let c = *c;
                        nbr[x as usize].insert(y);
                        nbr[y as usize].insert(x);
                        if c >= 2 {
                            open_nbr[x as usize].remove(&y);
                            open_nbr[y as usize].remove(&x);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The shortest cycle of 4..=`max_size` vertices through the open edge (u, v) that walks only open edges. Vertices
/// next to both u and v would put a chord on any such cycle, so they are excluded up front.
fn shortest_open_ring(u: u32, v: u32, open_nbr: &[BTreeSet<u32>], nbr: &[BTreeSet<u32>], max_size: usize) -> Option<Vec<u32>> {
    let blocked: BTreeSet<u32> = nbr[u as usize].intersection(&nbr[v as usize]).copied().collect();
    let mut parent: HashMap<u32, Option<u32>> = HashMap::from([(v, None)]);
    let mut frontier = vec![v];
    for _ in 0..max_size.saturating_sub(1) {
        let mut reached = Vec::new();
        for &x in &frontier {
            for &y in &open_nbr[x as usize] {
                if parent.contains_key(&y) || blocked.contains(&y) {
                    continue;
                }
                if y == u {
                    if x == v {
                        continue; // the edge (u, v) itself
                    }
                    let mut ring = vec![u];
                    let mut at = Some(x);
                    while let Some(p) = at {
                        ring.push(p);
                        at = parent[&p];
                    }
                    return Some(ring);
                }
                parent.insert(y, Some(x));
                reached.push(y);
            }
        }
        if reached.is_empty() {
            break;
        }
        frontier = reached;
    }
    None
}

fn is_chordless(ring: &[u32], nbr: &[BTreeSet<u32>]) -> bool {
    let n = ring.len();
    for i in 0..n.saturating_sub(2) {
        // ring[0] and ring[n-1] are neighbours on the ring, not a chord.
        let end = if i == 0 { n - 1 } else { n };
        for j in i + 2..end {
            if nbr[ring[i] as usize].contains(&ring[j]) {
                return false;
            }
        }
    }
    true
}

/// Minimum-area triangulation of a closed ring (O(n³) dynamic programme). The cost is (number of zero-area
/// triangles, total area), so collinear ring vertices give degenerate faces only when nothing else is possible.
fn min_area_triangulation(ring: &[u32], cells: &[[i32; 3]]) -> Vec<[u32; 3]> {
    let p: Vec<[f64; 3]> = ring.iter().map(|&i| cells[i as usize].map(|x| x as f64)).collect();
    min_area_fill(&p, |_, _| false).into_iter().map(|t| t.map(|k| ring[k])).collect()
}

/// [`min_area_triangulation`] of any closed polygon in 3D: triangles as indices into `p`, each in the polygon's
/// order, so they keep its winding. `taken(a, b)`: the polygon's corners a and b are joined by an edge elsewhere
/// already; a chord there would be its third face, so it counts as bad as a zero-area triangle.
pub fn min_area_fill(p: &[[f64; 3]], taken: impl Fn(usize, usize) -> bool) -> Vec<[usize; 3]> {
    let n = p.len();
    if n < 3 {
        return vec![];
    }
    let d = |i: usize, k: usize| -> [f64; 3] { std::array::from_fn(|c| p[k][c] - p[i][c]) };
    let area = |i: usize, k: usize, j: usize| -> f64 {
        let (a, b) = (d(i, k), d(i, j));
        let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    };
    let ptp2: f64 = (0..3)
        .map(|c| {
            let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), q| (lo.min(q[c]), hi.max(q[c])));
            (hi - lo) * (hi - lo)
        })
        .sum();
    let eps = 1e-9 * ptp2;
    let mut cost = vec![vec![(0u32, 0.0f64); n]; n];
    let mut split = vec![vec![usize::MAX; n]; n];
    for span in 2..n {
        for i in 0..n - span {
            let j = i + span;
            let mut best: Option<(u32, f64)> = None;
            for k in i + 1..j {
                let a = area(i, k, j);
                let c = (cost[i][k].0 + cost[k][j].0 + (a <= eps) as u32, cost[i][k].1 + cost[k][j].1 + a);
                if best.is_none_or(|b| c.0 < b.0 || (c.0 == b.0 && c.1 < b.1)) {
                    best = Some(c);
                    split[i][j] = k;
                }
            }
            let (bad, a) = best.unwrap();
            cost[i][j] = (bad + (span < n - 1 && taken(i, j)) as u32, a);
        }
    }
    let mut tris = Vec::new();
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, j)) = stack.pop() {
        if j - i < 2 {
            continue;
        }
        let k = split[i][j];
        tris.push([i, k, j]);
        stack.push((i, k));
        stack.push((k, j));
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tetrahedron's six edges give its four faces; a square with no diagonal gets two faces from the ring fill.
    #[test]
    fn faces_are_the_triangles_of_the_edge_graph() {
        let cells = [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]];
        let edges = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
        let mut f = faces_from_edges(&edges, &cells, true, 12);
        f.sort();
        assert_eq!(f, vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]);

        let square = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]];
        let ring = [[0, 1], [1, 2], [2, 3], [3, 0]];
        assert!(faces_from_edges(&ring, &square, false, 12).is_empty());
        let f = faces_from_edges(&ring, &square, true, 12);
        assert_eq!(f.len(), 2);
        // The two triangles cover the square once: every ring edge is used once, the diagonal twice.
        let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &f {
            for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *uses.entry(edge_key(x, y)).or_default() += 1;
            }
        }
        assert_eq!(uses.values().filter(|&&c| c == 1).count(), 4);
        assert_eq!(uses.values().filter(|&&c| c == 2).count(), 1);
    }

    /// A hexagonal ring of six open edges is closed with four triangles; with `max_ring` 5 it stays open.
    #[test]
    fn open_rings_are_filled_up_to_max_ring() {
        let cells: Vec<[i32; 3]> =
            (0..6).map(|i| [(100.0 * (i as f64 * 1.047).cos()) as i32, (100.0 * (i as f64 * 1.047).sin()) as i32, 0]).collect();
        let rim: Vec<[u32; 2]> = (0..6u32).map(|i| [i, (i + 1) % 6]).collect();
        assert_eq!(faces_from_edges(&rim, &cells, true, 12).len(), 4);
        assert!(faces_from_edges(&rim, &cells, true, 5).is_empty());
    }

    /// A tetrahedron with mixed windings comes out closed and facing outwards (positive volume, every edge once
    /// each way).
    #[test]
    fn orient_makes_a_closed_piece_face_out() {
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut faces = vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        orient(&pos, &mut faces);
        let mut directed = BTreeSet::new();
        for f in &faces {
            for k in 0..3 {
                assert!(directed.insert((f[k], f[(k + 1) % 3])), "edge used twice in one direction");
            }
        }
        // Face [0, 2, 1] (the one on z = 0) must look down, away from the inside.
        let down = faces.iter().find(|f| !f.contains(&3)).unwrap();
        let [a, b, c] = down.map(|i| pos[i as usize]);
        assert!(cross(sub(b, a), sub(c, a))[2] < 0.0);
    }

    #[test]
    fn vertex_positions_use_the_cell_centre() {
        assert_eq!(vertex_position([512, 0, 1023], [0.0, -1.0, 1.0]), [0.5 / 1024.0, -0.5, 0.5]);
    }

    /// A unit cube's six faces: the bounding box maps to `[-0.5, 0.5]` and the scaffold is the 64³ grid's shell.
    #[test]
    fn cube_scaffold_is_the_shell() {
        let pos: Vec<V3> = (0..8).map(|i| [(i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32]).collect();
        let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        let tris: Vec<[u32; 3]> = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
        let p = prepare(&pos, &tris).unwrap();
        assert_eq!(p.center, [0.5; 3]);
        assert_eq!(p.extent, 1.0);
        assert_eq!(p.cells.len(), 8);
        assert_eq!(p.faces.len(), 12);
        assert!(p.cells.iter().all(|c| c.iter().all(|&x| x == 0 || x == RES - 1)));
        // 64³ minus the 62³ inside.
        assert_eq!(p.active.len(), (64 * 64 * 64 - 62 * 62 * 62) as usize);
        assert_eq!(p.to_input([0.5, -0.5, 0.0]), [1.0, 0.0, 0.5]);
    }

    /// Vertices that fall into one 1024³ cell become one; the faces between them disappear.
    #[test]
    fn close_vertices_are_clustered() {
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1e-5, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let tris = vec![[0, 1, 2], [0, 3, 2], [0, 1, 4]];
        let p = prepare(&pos, &tris).unwrap();
        assert_eq!(p.faces.len(), 2);
        assert_eq!(p.cells.len(), 4);
    }
}
