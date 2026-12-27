//! Bake the high-detail model onto a new low-poly mesh: base colour, metallic-roughness and a
//! tangent-space normal map (MikkTSpace, the frame glTF and every engine expect).
//!
//! For every texel of the low mesh's UV atlas: find the surface point it stands for, look for the
//! nearest high-detail surface along the normal (both ways), and read that surface's paint and
//! normal. Texels no triangle covers are filled from their neighbours so seams don't show.

use image::{Rgb, RgbImage, Rgba, RgbaImage};
use parry3d::math::Vector;
use parry3d::query::Ray;
use parry3d::shape::CompositeShapeRef;
use rayon::prelude::*;

use crate::cleanup::Surface;
use crate::mesh::{TexturedMesh, V3, add, cross, dot, norm, scale, sub};

/// The low-poly mesh after unwrapping: one vertex per (position, uv) pair.
#[derive(Debug, Clone)]
pub struct LowMesh {
    pub positions: Vec<V3>,
    pub normals: Vec<V3>,
    pub uvs: Vec<[f32; 2]>,
    pub triangles: Vec<[u32; 3]>,
    /// MikkTSpace tangents per triangle corner (3 per triangle: xyz, handedness), filled by
    /// `compute_tangents`. Per corner, because MikkTSpace may give a shared vertex different
    /// tangents in different triangles; `export` splits such vertices.
    pub tangents: Vec<[f32; 4]>,
}

struct Mikk<'a>(&'a mut LowMesh);

impl mikktspace::Geometry for Mikk<'_> {
    fn num_faces(&self) -> usize {
        self.0.triangles.len()
    }
    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }
    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.0.positions[self.0.triangles[face][vert] as usize]
    }
    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.0.normals[self.0.triangles[face][vert] as usize]
    }
    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        self.0.uvs[self.0.triangles[face][vert] as usize]
    }
    fn set_tangent_encoded(&mut self, tangent: [f32; 4], face: usize, vert: usize) {
        self.0.tangents[face * 3 + vert] = tangent;
    }
}

impl LowMesh {
    pub fn compute_tangents(&mut self) -> bool {
        self.tangents = vec![[1.0, 0.0, 0.0, 1.0]; self.triangles.len() * 3];
        mikktspace::generate_tangents(&mut Mikk(self))
    }

    /// Per-vertex arrays for a GLB: a vertex is split wherever its corners' tangents differ.
    /// Returns (positions, normals, uvs, tangents, indices).
    #[allow(clippy::type_complexity)]
    pub fn export(&self) -> (Vec<V3>, Vec<V3>, Vec<[f32; 2]>, Vec<[f32; 4]>, Vec<u32>) {
        let mut map: std::collections::HashMap<(u32, [i32; 4]), u32> = std::collections::HashMap::new();
        let (mut p, mut n, mut u, mut t, mut idx) = (vec![], vec![], vec![], vec![], vec![]);
        for (ti, tri) in self.triangles.iter().enumerate() {
            for (k, &v) in tri.iter().enumerate() {
                let tg = self.tangents[ti * 3 + k];
                let key = (v, [(tg[0] * 512.0) as i32, (tg[1] * 512.0) as i32, (tg[2] * 512.0) as i32, tg[3] as i32]);
                let id = *map.entry(key).or_insert_with(|| {
                    p.push(self.positions[v as usize]);
                    n.push(self.normals[v as usize]);
                    u.push(self.uvs[v as usize]);
                    t.push(tg);
                    (p.len() - 1) as u32
                });
                idx.push(id);
            }
        }
        (p, n, u, t, idx)
    }
}

#[derive(Debug, Clone)]
pub struct BakeOptions {
    pub size: u32,
    /// How far from the low surface to look for the high one, as a share of the model's size.
    pub search: f32,
    /// Texels to grow each chart into its gutter.
    pub dilate: u32,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self { size: 2048, search: 0.016, dilate: 16 }
    }
}

pub struct Baked {
    pub base_color: RgbaImage,
    pub normal: RgbImage,
    pub metal_rough: RgbImage,
    /// Share of covered texels whose ray found no surface (fallback to the closest point).
    pub misses: f32,
}

fn bary(p: V3, a: V3, b: V3, c: V3) -> [f32; 3] {
    let v0 = sub(b, a);
    let v1 = sub(c, a);
    let v2 = sub(p, a);
    let (d00, d01, d11, d20, d21) = (dot(v0, v0), dot(v0, v1), dot(v1, v1), dot(v2, v0), dot(v2, v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-30 {
        return [1.0, 0.0, 0.0];
    }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    [1.0 - v - w, v, w]
}

fn sample(img: &RgbaImage, uv: [f32; 2]) -> [f32; 4] {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let x = (uv[0] * w - 0.5).clamp(0.0, w - 1.0);
    let y = (uv[1] * h - 0.5).clamp(0.0, h - 1.0);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(img.width() - 1), (y0 + 1).min(img.height() - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |x, y| img.get_pixel(x, y).0.map(|c| c as f32);
    let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
    std::array::from_fn(|k| (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy)
}

/// Which low triangle covers each texel, and where inside it.
///
/// A texel belongs to a triangle when its centre lies inside. A triangle smaller than a texel may hold no centre at
/// all, and a small chart made only of such triangles would then get no paint of its own: the gutter fill would give
/// it the colour of whichever chart lies next to it in the atlas (another part of the model). On a refined 1 M-face
/// mesh that was 61 % of the triangles, seen as skin flakes in the hair (docs/model-and-refine.md#unwrapping-large-meshes). So a triangle
/// without a texel also takes the free texel under its UV centre, sampled at its centre.
fn rasterize(low: &LowMesh, size: u32) -> Vec<Option<(u32, [f32; 3])>> {
    let s = size as f32;
    let mut g: Vec<Option<(u32, [f32; 3])>> = vec![None; (size * size) as usize];
    let mut has = vec![false; low.triangles.len()];
    for (ti, t) in low.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|i| {
            let uv = low.uvs[i as usize];
            [uv[0] * s, uv[1] * s, 0.0]
        });
        let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as u32;
        let x1 = (a[0].max(b[0]).max(c[0]).ceil() as u32).min(size - 1);
        let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as u32;
        let y1 = (a[1].max(b[1]).max(c[1]).ceil() as u32).min(size - 1);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let w = bary([x as f32 + 0.5, y as f32 + 0.5, 0.0], a, b, c);
                if w.iter().all(|&k| k >= -1e-4) {
                    let i = (y * size + x) as usize;
                    has[ti] = true;
                    if g[i].is_none() {
                        g[i] = Some((ti as u32, w));
                    }
                }
            }
        }
    }
    for (ti, t) in low.triangles.iter().enumerate() {
        if has[ti] {
            continue;
        }
        let c = t.iter().fold([0.0f32; 2], |c, &i| {
            let uv = low.uvs[i as usize];
            [c[0] + uv[0] / 3.0, c[1] + uv[1] / 3.0]
        });
        let x = ((c[0] * s) as u32).min(size - 1);
        let y = ((c[1] * s) as u32).min(size - 1);
        let i = (y * size + x) as usize;
        if g[i].is_none() {
            g[i] = Some((ti as u32, [1.0 / 3.0; 3]));
        }
    }
    g
}

pub fn bake(low: &LowMesh, high: &TexturedMesh, surface: &Surface, extent: f32, opts: &BakeOptions) -> Baked {
    let size = opts.size;
    let gbuf = rasterize(low, size);
    let reach = extent * opts.search;
    let shape = CompositeShapeRef(surface.trimesh());
    let interp = |t: &[u32; 3], w: [f32; 3], f: &dyn Fn(u32) -> V3| -> V3 {
        add(add(scale(f(t[0]), w[0]), scale(f(t[1]), w[1])), scale(f(t[2]), w[2]))
    };
    // Returns (high triangle, point on it), or None. Like a cage bake: start a little outside the
    // low surface and look inwards; take the first surface that faces outwards (Pixal3D meshes
    // have inner shells and sheets, which a nearest-hit search would pick up).
    let find = |p: V3, n: V3| -> (Option<(u32, V3)>, bool) {
        let cage = reach * 0.5;
        let dir = scale(n, -1.0);
        let mut origin = add(p, scale(n, cage));
        let mut travelled = 0.0;
        for _ in 0..6 {
            let ray = Ray::new(Vector::new(origin[0], origin[1], origin[2]), Vector::new(dir[0], dir[1], dir[2]));
            let Some((tri, hit)) = shape.cast_local_ray_and_get_normal(&ray, reach * 1.5 - travelled, false) else { break };
            let point = add(origin, scale(dir, hit.time_of_impact));
            let ht = high.triangles[tri as usize];
            let [a, b, c] = ht.map(|i| high.positions[i as usize]);
            let face_n = cross(sub(b, a), sub(c, a));
            if dot(face_n, n) > 0.0 {
                return (Some((tri, point)), true);
            }
            // An inward-facing (back) face: step through it and keep looking.
            let step = hit.time_of_impact + reach * 1e-3;
            travelled += step;
            origin = add(origin, scale(dir, step));
        }
        match shape.project_local_point_and_get_location(Vector::new(p[0], p[1], p[2]), f32::MAX, false) {
            Some((tri, proj, _)) => (Some((tri, [proj.point.x, proj.point.y, proj.point.z])), false),
            None => (None, false),
        }
    };

    let rows: Vec<(Vec<[u8; 4]>, Vec<[u8; 3]>, Vec<[u8; 3]>, Vec<bool>, u32, u32)> = (0..size)
        .into_par_iter()
        .map(|y| {
            let mut col = vec![[0u8; 4]; size as usize];
            let mut nrm = vec![[128u8, 128, 255]; size as usize];
            let mut mr = vec![[0u8, 200, 0]; size as usize];
            let mut set = vec![false; size as usize];
            let (mut covered, mut missed) = (0u32, 0u32);
            for x in 0..size {
                let Some((ti, w)) = gbuf[(y * size + x) as usize] else { continue };
                let t = low.triangles[ti as usize];
                let p = interp(&t, w, &|i| low.positions[i as usize]);
                let n = norm(interp(&t, w, &|i| low.normals[i as usize]));
                let tc = |k: usize| {
                    let q = low.tangents[ti as usize * 3 + k];
                    [q[0], q[1], q[2]]
                };
                let tan = add(add(scale(tc(0), w[0]), scale(tc(1), w[1])), scale(tc(2), w[2]));
                let sign = low.tangents[ti as usize * 3][3];
                covered += 1;
                let (found, hit) = find(p, n);
                if !hit {
                    missed += 1;
                }
                let Some((hti, hp)) = found else { continue };
                let ht = high.triangles[hti as usize];
                let hw = bary(hp, high.positions[ht[0] as usize], high.positions[ht[1] as usize], high.positions[ht[2] as usize]);
                let huv = {
                    let u = |k: usize| high.uvs[ht[k] as usize];
                    [u(0)[0] * hw[0] + u(1)[0] * hw[1] + u(2)[0] * hw[2], u(0)[1] * hw[0] + u(1)[1] * hw[1] + u(2)[1] * hw[2]]
                };
                let hn = norm(interp(&ht, hw, &|i| high.normals[i as usize]));
                let xi = x as usize;
                if let Some(img) = &high.base_color {
                    col[xi] = sample(img, huv).map(|c| c.round().clamp(0.0, 255.0) as u8);
                    col[xi][3] = 255;
                } else {
                    col[xi] = [200, 200, 200, 255];
                }
                if let Some(img) = &high.metal_rough {
                    let s = sample(img, huv);
                    mr[xi] = [0, s[1].round() as u8, s[2].round() as u8];
                }
                // High normal in the low mesh's tangent frame.
                let tt = norm(sub(tan, scale(n, dot(n, tan))));
                let bt = scale(cross(n, tt), sign);
                let ts = [dot(hn, tt), dot(hn, bt), dot(hn, n)];
                let ts = if ts[2] < 0.05 { norm([ts[0], ts[1], 0.05]) } else { norm(ts) };
                nrm[xi] = ts.map(|c| ((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
                set[xi] = true;
            }
            (col, nrm, mr, set, covered, missed)
        })
        .collect();

    let mut base = RgbaImage::new(size, size);
    let mut normal = RgbImage::new(size, size);
    let mut metal = RgbImage::new(size, size);
    let mut mask = vec![false; (size * size) as usize];
    let (mut covered, mut missed) = (0u64, 0u64);
    for (y, (col, nrm, mr, set, c, m)) in rows.into_iter().enumerate() {
        covered += c as u64;
        missed += m as u64;
        for x in 0..size as usize {
            base.put_pixel(x as u32, y as u32, Rgba(col[x]));
            normal.put_pixel(x as u32, y as u32, Rgb(nrm[x]));
            metal.put_pixel(x as u32, y as u32, Rgb(mr[x]));
            mask[y * size as usize + x] = set[x];
        }
    }
    let tri_chart = charts(low);
    let mut chart: Vec<u32> = gbuf.iter().map(|g| g.map(|(t, _)| tri_chart[t as usize]).unwrap_or(NO_CHART)).collect();
    for (c, &set) in chart.iter_mut().zip(&mask) {
        if !set {
            *c = NO_CHART;
        }
    }
    dilate(&mut base, Some(&mut normal), Some(&mut metal), &mut chart, opts.dilate);
    Baked { base_color: base, normal, metal_rough: metal, misses: if covered > 0 { missed as f32 / covered as f32 } else { 0.0 } }
}

const NO_CHART: u32 = u32::MAX;

/// Precompute UV chart ids per atlas texel for repeated [`refill_gutter_with_chart`] calls.
pub fn chart_map(low: &LowMesh, size: u32) -> Vec<u32> {
    let gbuf = rasterize(low, size);
    let tri_chart = charts(low);
    gbuf.iter().map(|g| g.map(|(t, _)| tri_chart[t as usize]).unwrap_or(NO_CHART)).collect()
}

/// Refill the UV gutter of a base-colour map using a precomputed [`chart_map`].
pub fn refill_gutter_with_chart(base: &mut RgbaImage, chart_src: &[u32], rounds: u32) {
    let size = base.width();
    if size == 0 || base.height() == 0 {
        return;
    }
    let mut chart = chart_src.to_vec();
    for (i, c) in chart.iter().enumerate() {
        if *c == NO_CHART {
            base.put_pixel(i as u32 % size, i as u32 / size, Rgba([0, 0, 0, 0]));
        }
    }
    dilate(base, None, None, &mut chart, rounds);
}

/// Refill the UV gutter of a base-colour map after its covered texels changed (Pixel Match):
/// uncovered texels are cleared and grown again from their own chart, `rounds` deep.
pub fn refill_gutter(base: &mut RgbaImage, low: &LowMesh, rounds: u32) {
    let size = base.width();
    if size == 0 || base.height() == 0 {
        return;
    }
    let mut chart = chart_map(low, size);
    for (i, c) in chart.iter().enumerate() {
        if *c == NO_CHART {
            base.put_pixel(i as u32 % size, i as u32 / size, Rgba([0, 0, 0, 0]));
        }
    }
    dilate(base, None, None, &mut chart, rounds);
}

/// UV chart of every low triangle: triangles sharing a vertex are in the same chart (the unwrap
/// splits vertices along seams, so connected pieces are exactly the charts).
pub fn charts(low: &LowMesh) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..low.positions.len() as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for t in &low.triangles {
        let a = find(&mut parent, t[0]);
        for &v in &t[1..] {
            let b = find(&mut parent, v);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut ids: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    low.triangles
        .iter()
        .map(|t| {
            let r = find(&mut parent, t[0]);
            let n = ids.len() as u32;
            *ids.entry(r).or_insert(n)
        })
        .collect()
}

/// A texel to fill: x, y, chart, colour / normal / metal-rough sums, and how many texels were summed.
type Grown = (u32, u32, u32, [u32; 4], [u32; 3], [u32; 3], u32);

/// Grow covered texels into empty neighbours, `rounds` texels deep, using a BFS frontier queue.
/// A new texel copies only the neighbours of one chart (the one with most of them), so the gutter
/// between two charts holds each chart's own colour rather than a blend of both: a blend shows as
/// a thin seam line once the texture is filtered or mip-mapped.
fn dilate(base: &mut RgbaImage, mut normal: Option<&mut RgbImage>, mut metal: Option<&mut RgbImage>, chart: &mut [u32], rounds: u32) {
    let (w, h) = (base.width() as i32, base.height() as i32);
    if w == 0 || h == 0 || rounds == 0 {
        return;
    }
    const NB: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)];
    let total = (w as usize) * (h as usize);
    let mut queued = vec![false; total];
    let mut frontier: Vec<(i32, i32)> = Vec::new();
    // Seed the frontier with uncovered pixels adjacent to at least one covered pixel.
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if chart[idx] == NO_CHART {
                continue;
            }
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let nidx = (ny * w + nx) as usize;
                    if chart[nidx] == NO_CHART && !queued[nidx] {
                        queued[nidx] = true;
                        frontier.push((nx, ny));
                    }
                }
            }
        }
    }
    for _ in 0..rounds {
        if frontier.is_empty() {
            break;
        }
        let normal_ref = normal.as_deref();
        let metal_ref = metal.as_deref();
        let grow: Vec<Grown> = frontier
            .par_iter()
            .filter_map(|&(x, y)| {
                if chart[(y * w + x) as usize] != NO_CHART {
                    return None;
                }
                let mut seen: [(u32, u32); 8] = [(NO_CHART, 0); 8];
                for (dx, dy) in NB {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let c = chart[(ny * w + nx) as usize];
                    if c == NO_CHART {
                        continue;
                    }
                    if let Some(s) = seen.iter_mut().find(|s| s.0 == c || s.0 == NO_CHART) {
                        s.0 = c;
                        s.1 += 1;
                    }
                }
                let pick = seen.iter().filter(|s| s.0 != NO_CHART).max_by_key(|s| (s.1, std::cmp::Reverse(s.0)))?.0;
                let (mut c, mut n, mut m, mut k) = ([0u32; 4], [0u32; 3], [0u32; 3], 0u32);
                for (dx, dy) in NB {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h || chart[(ny * w + nx) as usize] != pick {
                        continue;
                    }
                    let bc = base.get_pixel(nx as u32, ny as u32).0;
                    for i in 0..4 {
                        c[i] += bc[i] as u32;
                    }
                    if let Some(nimg) = normal_ref {
                        let nc = nimg.get_pixel(nx as u32, ny as u32).0;
                        for i in 0..3 {
                            n[i] += nc[i] as u32;
                        }
                    }
                    if let Some(mimg) = metal_ref {
                        let mc = mimg.get_pixel(nx as u32, ny as u32).0;
                        for i in 0..3 {
                            m[i] += mc[i] as u32;
                        }
                    }
                    k += 1;
                }
                Some((x as u32, y as u32, pick, c, n, m, k))
            })
            .collect();
        if grow.is_empty() {
            break;
        }
        let mut next_frontier = Vec::with_capacity(grow.len() * 2);
        for (x, y, pick, c, n, m, k) in grow {
            base.put_pixel(x, y, Rgba(c.map(|v| (v / k) as u8)));
            if let Some(nimg) = normal.as_deref_mut() {
                nimg.put_pixel(x, y, Rgb(n.map(|v| (v / k) as u8)));
            }
            if let Some(mimg) = metal.as_deref_mut() {
                mimg.put_pixel(x, y, Rgb(m.map(|v| (v / k) as u8)));
            }
            let (xi, yi) = (x as i32, y as i32);
            chart[(yi * w + xi) as usize] = pick;
            for (dx, dy) in NB {
                let (nx, ny) = (xi + dx, yi + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let nidx = (ny * w + nx) as usize;
                    if chart[nidx] == NO_CHART && !queued[nidx] {
                        queued[nidx] = true;
                        next_frontier.push((nx, ny));
                    }
                }
            }
        }
        frontier = next_frontier;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charts_follow_shared_vertices() {
        let low = LowMesh {
            positions: vec![[0.0; 3]; 7],
            normals: vec![[0.0, 0.0, 1.0]; 7],
            uvs: vec![[0.0; 2]; 7],
            triangles: vec![[0, 1, 2], [2, 1, 3], [4, 5, 6]],
            tangents: vec![],
        };
        assert_eq!(charts(&low), vec![0, 0, 1]);
    }

    #[test]
    fn a_triangle_smaller_than_a_texel_gets_its_own_texel() {
        // 8×8 texels: one big triangle over the lower left, one tiny triangle inside texel (6, 6) that holds no
        // texel centre (centres are at .5).
        let t = 1.0 / 8.0;
        let low = LowMesh {
            positions: vec![[0.0; 3]; 6],
            normals: vec![[0.0, 0.0, 1.0]; 6],
            uvs: vec![[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [6.1 * t, 6.1 * t], [6.3 * t, 6.1 * t], [6.1 * t, 6.3 * t]],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
            tangents: vec![],
        };
        let g = rasterize(&low, 8);
        assert_eq!(g[6 * 8 + 6].map(|(ti, _)| ti), Some(1));
        assert_eq!(g[0].map(|(ti, _)| ti), Some(0));
        assert_eq!(g.iter().filter(|c| c.is_some_and(|(ti, _)| ti == 1)).count(), 1);
    }

    #[test]
    fn dilation_keeps_charts_apart() {
        // Chart 0 red on the left, chart 1 blue on the right, a 2-texel gutter between.
        let (w, h) = (6u32, 1u32);
        let mut base = RgbaImage::new(w, h);
        let mut normal = RgbImage::new(w, h);
        let mut metal = RgbImage::new(w, h);
        let mut chart = vec![NO_CHART; 6];
        for x in 0..2 {
            base.put_pixel(x, 0, Rgba([255, 0, 0, 255]));
            chart[x as usize] = 0;
        }
        for x in 4..6 {
            base.put_pixel(x, 0, Rgba([0, 0, 255, 255]));
            chart[x as usize] = 1;
        }
        dilate(&mut base, Some(&mut normal), Some(&mut metal), &mut chart, 4);
        assert_eq!(base.get_pixel(2, 0).0, [255, 0, 0, 255]);
        assert_eq!(base.get_pixel(3, 0).0, [0, 0, 255, 255]);
        assert!(chart.iter().all(|&c| c != NO_CHART));
    }
}
