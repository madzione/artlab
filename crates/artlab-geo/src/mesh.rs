//! Plain mesh types for the game-ready pipeline: a polygon mesh (quads from the remesher) and a
//! textured triangle mesh (the high-detail source the bake reads from).

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::RgbaImage;

use crate::glb::Glb;

pub type V3 = [f32; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
pub fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-20 { scale(a, 1.0 / l) } else { [0.0, 0.0, 0.0] }
}

/// A polygon mesh: faces are vertex index lists (triangles, quads, n-gons).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolyMesh {
    pub positions: Vec<V3>,
    pub faces: Vec<Vec<u32>>,
}

impl PolyMesh {
    pub fn from_triangles(positions: Vec<V3>, tris: &[[u32; 3]]) -> Self {
        Self { positions, faces: tris.iter().map(|t| t.to_vec()).collect() }
    }

    pub fn read_obj(path: &Path) -> Result<Self> {
        let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
        let mut m = PolyMesh::default();
        for line in std::io::BufReader::new(f).lines() {
            let line = line?;
            let mut it = line.split_whitespace();
            match it.next() {
                Some("v") => {
                    let v: Vec<f32> = it.take(3).map(|x| x.parse().unwrap_or(0.0)).collect();
                    ensure!(v.len() == 3, "bad vertex line: {line}");
                    m.positions.push([v[0], v[1], v[2]]);
                }
                Some("f") => {
                    let n = m.positions.len() as i64;
                    let mut face = Vec::new();
                    for tok in it {
                        let i: i64 = tok.split('/').next().unwrap_or("").parse().with_context(|| format!("bad face: {line}"))?;
                        let i = if i < 0 { n + i } else { i - 1 };
                        ensure!(i >= 0 && i < n, "face index out of range: {line}");
                        face.push(i as u32);
                    }
                    if face.len() >= 3 {
                        m.faces.push(face);
                    }
                }
                _ => {}
            }
        }
        Ok(m)
    }

    pub fn write_obj(&self, path: &Path) -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(w, "# artlab")?;
        for p in &self.positions {
            writeln!(w, "v {} {} {}", p[0], p[1], p[2])?;
        }
        for f in &self.faces {
            write!(w, "f")?;
            for i in f {
                write!(w, " {}", i + 1)?;
            }
            writeln!(w)?;
        }
        Ok(())
    }

    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.faces.iter().flat_map(|f| (1..f.len() - 1).map(move |i| [f[0], f[i], f[i + 1]])).collect()
    }

    pub fn bounds(&self) -> (V3, V3) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    pub fn extent(&self) -> f32 {
        let (lo, hi) = self.bounds();
        (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max)
    }

    /// Merge vertices closer than `eps` (by grid), drop faces that collapse, drop unused vertices.
    pub fn weld(&mut self, eps: f32) {
        let mut map: HashMap<[i64; 3], u32> = HashMap::new();
        let mut remap = vec![0u32; self.positions.len()];
        let mut out = Vec::new();
        for (i, p) in self.positions.iter().enumerate() {
            let key = [(p[0] / eps).round() as i64, (p[1] / eps).round() as i64, (p[2] / eps).round() as i64];
            remap[i] = *map.entry(key).or_insert_with(|| {
                out.push(*p);
                (out.len() - 1) as u32
            });
        }
        self.positions = out;
        for f in &mut self.faces {
            for i in f.iter_mut() {
                *i = remap[*i as usize];
            }
            f.dedup();
            if f.len() > 1 && f.first() == f.last() {
                f.pop();
            }
        }
        self.faces.retain(|f| f.len() >= 3);
    }

    /// Drop vertices no face uses.
    pub fn compact(&mut self) {
        let mut used = vec![u32::MAX; self.positions.len()];
        let mut out = Vec::new();
        for f in &mut self.faces {
            for i in f.iter_mut() {
                if used[*i as usize] == u32::MAX {
                    used[*i as usize] = out.len() as u32;
                    out.push(self.positions[*i as usize]);
                }
                *i = used[*i as usize];
            }
        }
        self.positions = out;
    }

    /// Faces per connected component (sharing vertices), as lists of face indices.
    pub fn components(&self) -> Vec<Vec<usize>> {
        let mut parent: Vec<usize> = (0..self.positions.len()).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for f in &self.faces {
            let a = find(&mut parent, f[0] as usize);
            for &v in &f[1..] {
                let b = find(&mut parent, v as usize);
                if a != b {
                    parent[b] = a;
                }
            }
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let r = find(&mut parent, f[0] as usize);
            groups.entry(r).or_default().push(fi);
        }
        let mut out: Vec<Vec<usize>> = groups.into_values().collect();
        out.sort_by_key(|g| std::cmp::Reverse(g.len()));
        out
    }

    /// Drop connected parts with fewer than `ratio` of the faces (debris; d3v3-cli's `--min-part`), always keeping the
    /// largest. Returns (parts kept, parts before).
    pub fn drop_small_parts(&mut self, ratio: f64) -> (usize, usize) {
        let parts = self.components();
        let before = parts.len();
        let least = (self.faces.len() as f64 * ratio).ceil() as usize;
        let kept: Vec<&Vec<usize>> = parts.iter().enumerate().filter(|(i, p)| *i == 0 || p.len() >= least).map(|(_, p)| p).collect();
        if kept.len() < before {
            let mut keep = vec![false; self.faces.len()];
            kept.iter().flat_map(|p| p.iter()).for_each(|&f| keep[f] = true);
            let mut i = 0;
            self.faces.retain(|_| {
                i += 1;
                keep[i - 1]
            });
            self.compact();
        }
        (kept.len(), before)
    }

    /// Area-weighted vertex normals.
    pub fn vertex_normals(&self) -> Vec<V3> {
        let mut n = vec![[0.0f32; 3]; self.positions.len()];
        for t in self.triangles() {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let fnrm = cross(sub(b, a), sub(c, a));
            for i in t {
                n[i as usize] = add(n[i as usize], fnrm);
            }
        }
        n.into_iter().map(norm).collect()
    }

    /// Edge → number of faces using it (undirected).
    pub fn edge_use(&self) -> HashMap<(u32, u32), u32> {
        let mut m = HashMap::new();
        for f in &self.faces {
            for k in 0..f.len() {
                let (a, b) = (f[k], f[(k + 1) % f.len()]);
                *m.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        m
    }
}

/// Health numbers for a quality report.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Health {
    pub faces: usize,
    pub quads: usize,
    pub triangles_equivalent: usize,
    pub vertices: usize,
    pub nonmanifold_edges: usize,
    pub boundary_edges: usize,
    /// Interior vertices whose valence isn't 4 (quad-mesh singularities).
    pub irregular_vertices: usize,
    pub components: usize,
}

pub fn health(m: &PolyMesh) -> Health {
    let eu = m.edge_use();
    let mut valence = vec![0u32; m.positions.len()];
    let mut on_boundary = vec![false; m.positions.len()];
    for (&(a, b), &n) in &eu {
        valence[a as usize] += 1;
        valence[b as usize] += 1;
        if n == 1 {
            on_boundary[a as usize] = true;
            on_boundary[b as usize] = true;
        }
    }
    Health {
        faces: m.faces.len(),
        quads: m.faces.iter().filter(|f| f.len() == 4).count(),
        triangles_equivalent: m.faces.iter().map(|f| f.len() - 2).sum(),
        vertices: m.positions.len(),
        nonmanifold_edges: eu.values().filter(|&&n| n > 2).count(),
        boundary_edges: eu.values().filter(|&&n| n == 1).count(),
        irregular_vertices: valence.iter().zip(&on_boundary).filter(|(v, b)| **v != 4 && **v > 0 && !**b).count(),
        components: m.components().len(),
    }
}

impl TexturedMesh {
    /// Smooth normals pooled by position (area-weighted), ignoring UV-seam splits. post-replay
    /// writes one face's normal per split vertex, which bakes as facets.
    pub fn smooth_normals(&mut self) {
        let mut key_of: HashMap<[i64; 3], usize> = HashMap::new();
        let ext = PolyMesh { positions: self.positions.clone(), faces: vec![] }.extent().max(1e-9);
        let q = 1e6 / ext;
        let group: Vec<usize> = self
            .positions
            .iter()
            .map(|p| {
                let k = [(p[0] * q).round() as i64, (p[1] * q).round() as i64, (p[2] * q).round() as i64];
                let n = key_of.len();
                *key_of.entry(k).or_insert(n)
            })
            .collect();
        let mut acc = vec![[0.0f32; 3]; key_of.len()];
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let fnrm = cross(sub(b, a), sub(c, a));
            for i in t {
                acc[group[*i as usize]] = add(acc[group[*i as usize]], fnrm);
            }
        }
        self.normals = group.iter().map(|&g| norm(acc[g])).collect();
    }
}

/// A textured triangle mesh read from a GLB: the bake source.
#[derive(Debug, Clone)]
pub struct TexturedMesh {
    pub positions: Vec<V3>,
    pub normals: Vec<V3>,
    pub uvs: Vec<[f32; 2]>,
    pub triangles: Vec<[u32; 3]>,
    pub base_color: Option<RgbaImage>,
    /// glTF packing: G = roughness, B = metallic.
    pub metal_rough: Option<RgbaImage>,
}

/// A material's images as stored (for copying them without re-encoding).
#[derive(Default)]
pub struct MaterialImages {
    pub base_color: Option<crate::glb::EmbeddedImage>,
    pub metal_rough: Option<crate::glb::EmbeddedImage>,
    pub normal: Option<crate::glb::EmbeddedImage>,
    pub metallic: f32,
    pub roughness: f32,
}

impl Glb {
    /// The encoded bytes and MIME type of a texture's image, as stored.
    pub fn texture_bytes(&self, tex_index: u64) -> Result<crate::glb::EmbeddedImage> {
        let tex = &self.json["textures"][tex_index as usize];
        let src = tex.get("source").and_then(|v| v.as_u64()).context("texture without a PNG or JPEG image")?;
        let image = &self.json["images"][src as usize];
        let mime = match image.get("mimeType").and_then(|m| m.as_str()) {
            Some("image/png") => "image/png",
            Some("image/jpeg") => "image/jpeg",
            other => bail!("unsupported image type {other:?}"),
        };
        let view = image.get("bufferView").and_then(|v| v.as_u64()).context("image not embedded")?;
        let v = &self.json["bufferViews"][view as usize];
        let off = v.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let len = v["byteLength"].as_u64().context("bufferView length")? as usize;
        Ok(crate::glb::EmbeddedImage { bytes: self.bin.get(off..off + len).context("image past buffer")?.to_vec(), mime })
    }

    /// The first material's colour, metal-roughness and normal images, as stored.
    pub fn material_images(&self) -> Result<MaterialImages> {
        let mut out = MaterialImages { metallic: 1.0, roughness: 1.0, ..Default::default() };
        let Some(mat) = self.json.get("materials").and_then(|m| m.get(0)) else { return Ok(out) };
        let pbr = &mat["pbrMetallicRoughness"];
        if let Some(t) = pbr.get("baseColorTexture").and_then(|t| t["index"].as_u64()) {
            out.base_color = Some(self.texture_bytes(t)?);
        }
        if let Some(t) = pbr.get("metallicRoughnessTexture").and_then(|t| t["index"].as_u64()) {
            out.metal_rough = Some(self.texture_bytes(t)?);
        }
        if let Some(t) = mat.get("normalTexture").and_then(|t| t["index"].as_u64()) {
            out.normal = Some(self.texture_bytes(t)?);
        }
        out.metallic = pbr.get("metallicFactor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        out.roughness = pbr.get("roughnessFactor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn image_of_texture_for_test(&self, tex_index: u64) -> RgbaImage {
        self.image_of_texture(tex_index).unwrap()
    }

    fn image_of_texture(&self, tex_index: u64) -> Result<RgbaImage> {
        let tex = &self.json["textures"][tex_index as usize];
        let src = tex
            .get("source")
            .or_else(|| tex.get("extensions").and_then(|e| e.get("EXT_texture_webp")).and_then(|e| e.get("source")))
            .and_then(|v| v.as_u64())
            .context("texture without an image")?;
        let view = self.json["images"][src as usize].get("bufferView").and_then(|v| v.as_u64()).context("image not embedded")?;
        let v = &self.json["bufferViews"][view as usize];
        let off = v.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let len = v["byteLength"].as_u64().context("bufferView length")? as usize;
        let end = off.checked_add(len).context("image bufferView overflow")?;
        let bytes = self.bin.get(off..end).context("image bufferView past buffer")?;
        Ok(image::load_from_memory(bytes)?.to_rgba8())
    }

    /// Floats of an accessor with `comps` components (FLOAT only).
    pub fn read_floats(&self, accessor: usize, comps: usize) -> Result<Vec<f32>> {
        let a = &self.json["accessors"][accessor];
        ensure!(a["componentType"].as_u64() == Some(crate::glb::FLOAT), "accessor {accessor} is not float");
        let count = a["count"].as_u64().context("count")? as usize;
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().context("bufferView")? as usize];
        let elem_bytes = comps.checked_mul(4).context("accessor width overflow")?;
        let stride = view.get("byteStride").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(elem_bytes);
        let start = (view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
            .checked_add(a.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
            .context("accessor offset overflow")?;
        if count > 0 {
            let last_end = count
                .checked_sub(1)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|s| start.checked_add(s))
                .and_then(|o| o.checked_add(elem_bytes))
                .context("accessor range overflow")?;
            ensure!(last_end <= self.bin.len(), "accessor past buffer");
        }
        let total = count.checked_mul(comps).context("accessor count overflow")?;
        let mut out = Vec::with_capacity(total);
        for i in 0..count {
            for k in 0..comps {
                let o = start + i * stride + k * 4;
                out.push(f32::from_le_bytes(self.bin[o..o + 4].try_into().unwrap()));
            }
        }
        Ok(out)
    }

    pub fn read_indices(&self, accessor: usize) -> Result<Vec<u32>> {
        let a = &self.json["accessors"][accessor];
        let count = a["count"].as_u64().context("count")? as usize;
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().context("bufferView")? as usize];
        let start = (view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
            .checked_add(a.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
            .context("indices offset overflow")?;
        let size = match a["componentType"].as_u64() {
            Some(5121) => 1usize,
            Some(5123) => 2,
            Some(5125) => 4,
            other => bail!("unsupported index type {other:?}"),
        };
        let end = count.checked_mul(size).and_then(|len| start.checked_add(len)).context("indices range overflow")?;
        let b = self.bin.get(start..end).context("indices past buffer")?;
        Ok((0..count)
            .map(|i| match size {
                1 => b[i] as u32,
                2 => u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32,
                _ => u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()),
            })
            .collect())
    }

    /// All primitives of all meshes, merged (node transforms are not applied; ours have none).
    pub fn textured_mesh(&self) -> Result<TexturedMesh> {
        let mut m =
            TexturedMesh { positions: vec![], normals: vec![], uvs: vec![], triangles: vec![], base_color: None, metal_rough: None };
        let meshes = self.json["meshes"].as_array().cloned().unwrap_or_default();
        for mesh in &meshes {
            for p in mesh["primitives"].as_array().cloned().unwrap_or_default() {
                let attrs = &p["attributes"];
                let base = m.positions.len() as u32;
                let pos = self.read_floats(attrs["POSITION"].as_u64().context("POSITION")? as usize, 3)?;
                let n = pos.len() / 3;
                m.positions.extend(pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
                match attrs.get("NORMAL").and_then(|v| v.as_u64()) {
                    Some(i) => {
                        let ns = self.read_floats(i as usize, 3)?;
                        ensure!(ns.len() / 3 == n, "NORMAL count does not match POSITION");
                        m.normals.extend(ns.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
                    }
                    None => m.normals.extend(std::iter::repeat_n([0.0, 0.0, 0.0], n)),
                }
                match attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                    Some(i) => {
                        let uvs = self.read_floats(i as usize, 2)?;
                        ensure!(uvs.len() / 2 == n, "TEXCOORD_0 count does not match POSITION");
                        m.uvs.extend(uvs.chunks_exact(2).map(|c| [c[0], c[1]]));
                    }
                    None => m.uvs.extend(std::iter::repeat_n([0.0, 0.0], n)),
                }
                let idx: Vec<u32> = match p.get("indices").and_then(|v| v.as_u64()) {
                    Some(i) => self.read_indices(i as usize)?,
                    None => (0..n as u32).collect(),
                };
                ensure!(idx.iter().all(|&i| (i as usize) < n), "primitive index out of range");
                m.triangles.extend(idx.chunks_exact(3).map(|c| [c[0] + base, c[1] + base, c[2] + base]));
                if m.base_color.is_none() {
                    if let Some(mat) = p.get("material").and_then(|v| v.as_u64()) {
                        let pbr = &self.json["materials"][mat as usize]["pbrMetallicRoughness"];
                        if let Some(t) = pbr.get("baseColorTexture").and_then(|t| t["index"].as_u64()) {
                            m.base_color = Some(self.image_of_texture(t)?);
                        }
                        if let Some(t) = pbr.get("metallicRoughnessTexture").and_then(|t| t["index"].as_u64()) {
                            m.metal_rough = Some(self.image_of_texture(t)?);
                        }
                    }
                }
            }
        }
        // Missing normals: compute smooth ones.
        if m.normals.iter().all(|n| *n == [0.0, 0.0, 0.0]) {
            let pm = PolyMesh::from_triangles(m.positions.clone(), &m.triangles);
            m.normals = pm.vertex_normals();
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> PolyMesh {
        PolyMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]],
            faces: vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]],
        }
    }

    #[test]
    fn small_parts_are_dropped_the_largest_kept() {
        // a cube (6 faces) and a lone triangle far away: 1 of 7 faces is under 20 %
        let mut m = cube();
        m.positions.extend([[5., 5., 5.], [6., 5., 5.], [5., 6., 5.]]);
        m.faces.push(vec![8, 9, 10]);
        assert_eq!(m.drop_small_parts(0.2), (1, 2));
        assert_eq!((m.faces.len(), m.positions.len()), (6, 8));
        // nothing under the share: unchanged
        assert_eq!(m.drop_small_parts(0.2), (1, 1));
        assert_eq!(m.faces.len(), 6);
    }

    #[test]
    fn cube_is_healthy() {
        let h = health(&cube());
        assert_eq!((h.quads, h.nonmanifold_edges, h.boundary_edges, h.components), (6, 0, 0, 1));
        // A cube's corners have valence 3: all 8 are irregular for a quad mesh.
        assert_eq!(h.irregular_vertices, 8);
    }

    #[test]
    fn obj_round_trip_and_weld() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.obj");
        cube().write_obj(&p).unwrap();
        let mut m = PolyMesh::read_obj(&p).unwrap();
        assert_eq!(m, cube());
        m.positions.push([0.0, 0.0, 1e-7]); // a duplicate of vertex 0, then used by a face
        m.faces.push(vec![8, 1, 2]);
        m.weld(1e-5);
        assert_eq!(m.positions.len(), 8);
        assert_eq!(m.faces.last().unwrap(), &vec![0, 1, 2]);
    }
}
