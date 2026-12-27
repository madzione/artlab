//! The CPU stages of Game-ready (docs/game-ready.md), shared by the pipeline step and the
//! `gameready` example. The quad remesher (AutoRemesher) runs between [`Source::watertight`] and
//! [`tidy`] as a child process; that part lives with the callers.
//!
//! ```text
//! Source::load (high GLB, smooth normals, BVH) → watertight (voxel remesh) → [AutoRemesher]
//!   → tidy (clean + relax/project) → build_lod (xatlas, tangents, bake) → [pixel_match] → Placement → to_glb / write_quad_obj
//! ```

use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use image::{RgbImage, imageops::FilterType};

use crate::bake::{BakeOptions, Baked, LowMesh, bake};
use crate::cleanup::{CleanReport, Surface, clean, fill_holes_min_area, relax_and_project, remove_broken};
use crate::glb::{EmbeddedImage, Glb, TexturedGlb};
use crate::mesh::{Health, PolyMesh, TexturedMesh, V3, health};
use crate::pixel_match::{PaintMesh, Painted, Settings as PmSettings, View, fade_normals, paint};
use crate::remesh::{RemeshReport, voxel_remesh};
use crate::sheet::{self, IDENTITY, Mat3};

/// The full-detail model every level of detail is baked from.
pub struct Source {
    pub high: TexturedMesh,
    pub surface: Surface,
    /// Bounding-box diagonal.
    pub extent: f32,
    pub bounds: (V3, V3),
}

impl Source {
    pub fn load(path: &Path) -> Result<Self> {
        let mut high = Glb::read(path)?.textured_mesh()?;
        ensure!(!high.triangles.is_empty(), "{} has no triangles", path.display());
        high.smooth_normals();
        let poly = PolyMesh { positions: high.positions.clone(), faces: vec![] };
        let (extent, bounds) = (poly.extent(), poly.bounds());
        let surface = Surface::new(&high.positions, &high.triangles)?;
        Ok(Self { high, surface, extent, bounds })
    }

    /// One closed, manifold piece for the remesher (it fails on Pixal3D's open, multi-part
    /// output). `voxel_frac` is the voxel size as a share of the extent (0.003 in the spike).
    pub fn watertight(&self, voxel_frac: f32) -> (PolyMesh, RemeshReport) {
        voxel_remesh(&self.high.positions, &self.high.triangles, self.extent * voxel_frac, 0.02)
    }
}

/// The remesher's quads after repair.
pub struct Tidied {
    pub mesh: PolyMesh,
    pub clean: CleanReport,
    pub health: Health,
}

/// Remove broken faces, fill holes, relax and pull every vertex back onto the high surface.
pub fn tidy(mut quads: PolyMesh, src: &Source) -> Tidied {
    let clean = clean(&mut quads, 4.0, 0.02);
    relax_and_project(&mut quads, &src.surface, 3, 0.5);
    let health = health(&quads);
    Tidied { mesh: quads, clean, health }
}

/// An edge this many times the median marks a LATO.2 face as stray. LATO.2 lays out long triangles on flat parts on
/// purpose, so this is looser than AutoRemesher's 4.
pub const STRAY_EDGE: f32 = 8.0;

/// LATO.2's triangles after repair (docs/game-ready.md#triangles-with-lato2): stray long faces, flaps on non-manifold edges and specks
/// removed, holes filled, and every vertex pulled onto the high surface. No relaxing: that would smooth away the layout that
/// is LATO.2's point. The winding is made consistent once the flaps on non-manifold edges are gone (they would
/// split it), and twisted spots no winding fits are opened up ([`crate::lato::untwist`]), before the holes are
/// found by their open half-edges. Holes are zipped shut with their minimum-area triangulation (LATO.2's holes are
/// mostly long cracks). Pieces down to 0.2 % of the biggest stay: LATO.2 makes a bracer or a pouch its own piece.
pub fn tidy_triangles(mut tris: PolyMesh, src: &Source, long_factor: f32) -> Tidied {
    let mut clean = remove_broken(&mut tris, long_factor, 0.002);
    // A fill can meet another fill's chord; a second round repairs what the first one left.
    for round in 0..2 {
        if round > 0 {
            let again = remove_broken(&mut tris, f32::INFINITY, 0.0);
            clean.nonmanifold_faces += again.nonmanifold_faces;
        }
        let mut faces: Vec<[u32; 3]> = tris.faces.iter().filter(|f| f.len() == 3).map(|f| [f[0], f[1], f[2]]).collect();
        clean.nonmanifold_faces += crate::lato::untwist(&tris.positions, &mut faces);
        tris.faces = faces.iter().map(|f| f.to_vec()).collect();
        clean.holes_filled += fill_holes_min_area(&mut tris, 400);
    }
    tris.compact();
    relax_and_project(&mut tris, &src.surface, 1, 0.0);
    let health = health(&tris);
    Tidied { mesh: tris, clean, health }
}

/// One finished level of detail, still in the source's frame.
pub struct Lod {
    pub tidied: Tidied,
    pub uv: artlab_xatlas::Unwrapped,
    pub low: LowMesh,
    pub baked: Baked,
    pub texture: u32,
}

impl Lod {
    /// Triangles in the GLB.
    pub fn triangles(&self) -> usize {
        self.low.triangles.len()
    }
}

/// Gutter between UV charts: wider on bigger atlases so mip levels don't bleed across charts.
pub fn padding_for(texture: u32) -> u32 {
    (texture / 256).clamp(4, 16)
}

/// UVs, tangents and the bake for one level of detail.
pub fn build_lod(tidied: Tidied, src: &Source, texture: u32) -> Result<Lod> {
    build_lod_padded(tidied, src, texture, padding_for(texture))
}

/// [`build_lod`] with a chosen gutter between UV charts (texels).
pub fn build_lod_padded(tidied: Tidied, src: &Source, texture: u32, padding: u32) -> Result<Lod> {
    let padding = padding.max(1);
    let uv = artlab_xatlas::unwrap(
        &tidied.mesh.positions,
        &tidied.mesh.faces,
        artlab_xatlas::Options { resolution: texture, padding, ..Default::default() },
    )
    .map_err(anyhow::Error::msg)?;
    let nrm = tidied.mesh.vertex_normals();
    let mut low = LowMesh {
        positions: uv.xref.iter().map(|&i| tidied.mesh.positions[i as usize]).collect(),
        normals: uv.xref.iter().map(|&i| nrm[i as usize]).collect(),
        uvs: uv.uv.clone(),
        triangles: uv.triangles(),
        tangents: vec![],
    };
    ensure!(low.compute_tangents(), "tangent generation failed");
    let baked = bake(
        &low,
        &src.high,
        &src.surface,
        src.extent,
        &BakeOptions { size: texture, dilate: (padding * 2).max(16), ..Default::default() },
    );
    Ok(Lod { tidied, uv, low, baked, texture })
}

/// Pixel Match on a finished LOD (docs/images-for-3d.md#pixel-match): the base colour takes the pictures' own pixels where
/// they can be trusted, the UV gutter is grown again from the new colours, and the normal map
/// fades to flat where a picture painted (it carries its own shading there). Must run before
/// [`Placement`]: the cameras live in the source's frame.
pub fn pixel_match(lod: &mut Lod, views: &[View], mesh_scale: f64, settings: &PmSettings) -> Painted {
    let mesh = PaintMesh { positions: &lod.low.positions, normals: &lod.low.normals, uvs: &lod.low.uvs, triangles: &lod.low.triangles };
    let painted = paint(&mut lod.baked.base_color, &mesh, views, mesh_scale, settings);
    let size = lod.texture;
    crate::bake::refill_gutter(&mut lod.baked.base_color, &lod.low, (padding_for(size) * 2).max(16));
    fade_normals(&mut lod.baked.normal, &painted.trust, size, 4.0 * size as f32 / 2048.0);
    painted
}

/// A turn, a uniform scale and an offset: the model stands on y = 0, centred on x/z. The turn
/// stands a prop of a sheet up (docs/props-and-painting.md#prop-sheets); it is the identity otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    pub rot: Mat3,
    pub scale: f32,
    pub offset: V3,
}

impl Placement {
    /// From the source's bounds, so every LOD gets the same transform.
    pub fn standing(bounds: (V3, V3), height: f32) -> Self {
        let (lo, hi) = bounds;
        let h = (hi[1] - lo[1]).max(1e-9);
        let scale = height / h;
        let centre = [(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5];
        Self { rot: IDENTITY, scale, offset: [-centre[0] * scale, -centre[1] * scale, -centre[2] * scale] }
    }

    /// `points` turned by `rot`, then scaled by `scale`, standing on y = 0 centred on x/z, moved
    /// `shift` along x (a lineup).
    pub fn turned(points: &[V3], rot: Mat3, scale: f32, shift: f32) -> Self {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &p in points {
            let q = sheet::apply(&rot, p);
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        let centre = [(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5];
        Self { rot, scale, offset: [shift - centre[0] * scale, -centre[1] * scale, -centre[2] * scale] }
    }

    pub fn apply(&self, p: V3) -> V3 {
        let p = sheet::apply(&self.rot, p);
        [p[0] * self.scale + self.offset[0], p[1] * self.scale + self.offset[1], p[2] * self.scale + self.offset[2]]
    }

    /// A normal or tangent direction.
    pub fn turn(&self, d: V3) -> V3 {
        sheet::apply(&self.rot, d)
    }
}

impl Placement {
    /// A placed point back in the source's frame.
    pub fn undo(&self, p: V3) -> V3 {
        let q = [(p[0] - self.offset[0]) / self.scale, (p[1] - self.offset[1]) / self.scale, (p[2] - self.offset[2]) / self.scale];
        self.unturn(q)
    }

    /// A placed direction back in the source's frame (the turn is a rotation: its transpose undoes it).
    pub fn unturn(&self, d: V3) -> V3 {
        let r = &self.rot;
        [0, 1, 2].map(|i| r[0][i] * d[0] + r[1][i] * d[1] + r[2][i] * d[2])
    }
}

/// A finished LOD read back from its GLB, in the source's frame (`place` is how it was placed):
/// Skins re-bake new maps onto the very same mesh and UVs (docs/props-and-painting.md#skins). Tangents are the file's
/// own when it has them.
pub fn low_from_glb(glb: &Glb, place: Placement) -> Result<LowMesh> {
    use anyhow::Context;
    let m = glb.textured_mesh()?;
    let prim = &glb.json["meshes"][0]["primitives"][0];
    let file_tangents = match prim["attributes"].get("TANGENT").and_then(|v| v.as_u64()) {
        Some(a) => Some(glb.read_floats(a as usize, 4).context("tangents")?),
        None => None,
    };
    let mut low = LowMesh {
        positions: m.positions.iter().map(|&p| place.undo(p)).collect(),
        normals: m.normals.iter().map(|&n| place.unturn(n)).collect(),
        uvs: m.uvs,
        triangles: m.triangles,
        tangents: vec![],
    };
    match file_tangents.filter(|t| t.len() == low.positions.len() * 4) {
        Some(t) => {
            low.tangents = low
                .triangles
                .iter()
                .flat_map(|tri| {
                    tri.map(|v| {
                        let q = &t[v as usize * 4..v as usize * 4 + 4];
                        let d = place.unturn([q[0], q[1], q[2]]);
                        [d[0], d[1], d[2], q[3]]
                    })
                })
                .collect()
        }
        None => ensure!(low.compute_tangents(), "tangent generation failed"),
    }
    Ok(low)
}

/// New maps for an existing LOD from `src` (a full model with the same shape and new paint),
/// with Pixel Match from `views` when given. Returns the bake and what Pixel Match did.
pub fn rebake(low: &LowMesh, src: &Source, texture: u32, views: Option<(&[View], f64)>, settings: &PmSettings) -> (Baked, Option<Painted>) {
    let padding = padding_for(texture);
    let mut baked =
        bake(low, &src.high, &src.surface, src.extent, &BakeOptions { size: texture, dilate: (padding * 2).max(16), ..Default::default() });
    let painted = views.map(|(v, scale)| {
        let mesh = PaintMesh { positions: &low.positions, normals: &low.normals, uvs: &low.uvs, triangles: &low.triangles };
        let painted = paint(&mut baked.base_color, &mesh, v, scale, settings);
        crate::bake::refill_gutter(&mut baked.base_color, low, (padding * 2).max(16));
        fade_normals(&mut baked.normal, &painted.trust, texture, 4.0 * texture as f32 / 2048.0);
        painted
    });
    (baked, painted)
}

/// A bake's maps encoded like [`encode_maps`] does: colour JPEG, normal PNG (when `normal`),
/// metal-roughness JPEG at most `mr_cap` texels (when `metal_rough`).
pub fn encode_baked(baked: &Baked, normal: bool, metal_rough: bool, mr_cap: u32) -> Result<Maps> {
    let base = image::DynamicImage::ImageRgba8(baked.base_color.clone()).to_rgb8();
    let normal = if normal { Some(png(&baked.normal)?) } else { None };
    let metal_rough = if metal_rough {
        let mr = &baked.metal_rough;
        let cap = mr_cap.max(64);
        let img = if mr.width() > cap { image::imageops::resize(mr, cap, cap, FilterType::Triangle) } else { mr.clone() };
        Some(jpeg(&img, 92)?)
    } else {
        None
    };
    Ok(Maps { base_color: jpeg(&base, 90)?, normal, metal_rough })
}

/// The maps of one LOD, encoded for embedding and for loose files.
pub struct Maps {
    /// JPEG.
    pub base_color: Vec<u8>,
    /// PNG (lossy compression shows as blocky lighting).
    pub normal: Option<Vec<u8>>,
    /// JPEG, at most `mr_cap` texels.
    pub metal_rough: Option<Vec<u8>>,
}

fn jpeg(img: &RgbImage, q: u8) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, q).encode_image(img)?;
    Ok(out.into_inner())
}

fn png(img: &RgbImage) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// `surface_maps` off keeps the colour only. The metallic-roughness map is only written when
/// the source has one (otherwise the bake holds a constant).
pub fn encode_maps(lod: &Lod, src: &Source, surface_maps: bool, mr_cap: u32) -> Result<Maps> {
    encode_baked(&lod.baked, surface_maps, surface_maps && src.high.metal_rough.is_some(), mr_cap)
}

pub fn to_glb(lod: &Lod, place: Placement, name: &str, maps: &Maps) -> Glb {
    let (p, n, u, t, idx) = lod.low.export();
    let p: Vec<V3> = p.into_iter().map(|q| place.apply(q)).collect();
    let n: Vec<V3> = n.into_iter().map(|d| place.turn(d)).collect();
    let t: Vec<[f32; 4]> = t
        .into_iter()
        .map(|q| {
            let d = place.turn([q[0], q[1], q[2]]);
            [d[0], d[1], d[2], q[3]]
        })
        .collect();
    let img = |b: &Vec<u8>, mime| EmbeddedImage { bytes: b.clone(), mime };
    Glb::from_textured(TexturedGlb {
        name,
        positions: &p,
        normals: &n,
        tangents: maps.normal.as_ref().map(|_| t.as_slice()),
        uvs: &u,
        indices: &idx,
        base_color: Some(img(&maps.base_color, "image/jpeg")),
        metal_rough: maps.metal_rough.as_ref().map(|b| img(b, "image/jpeg")),
        normal_map: maps.normal.as_ref().map(|b| img(b, "image/png")),
        metallic: 0.0,
        roughness: 0.8,
    })
}

/// The real quads with their UVs, for modelling tools (GLB can only hold triangles).
/// `texture` names the colour map in a `.mtl` beside it.
pub fn write_quad_obj(path: &Path, lod: &Lod, place: Placement, texture: Option<&str>) -> Result<()> {
    let mtl = path.with_extension("mtl");
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "# artlab game-ready quads")?;
    if let Some(tex) = texture {
        let mtl_name = mtl.file_name().unwrap_or_default().to_string_lossy();
        writeln!(w, "mtllib {mtl_name}\nusemtl gameready")?;
        std::fs::write(&mtl, format!("newmtl gameready\nKd 1 1 1\nmap_Kd {tex}\n"))?;
    }
    for p in &lod.tidied.mesh.positions {
        let q = place.apply(*p);
        writeln!(w, "v {} {} {}", q[0], q[1], q[2])?;
    }
    // OBJ's texture origin is bottom-left; glTF's (and xatlas') is top-left.
    for t in &lod.uv.uv {
        writeln!(w, "vt {} {}", t[0], 1.0 - t[1])?;
    }
    for f in &lod.uv.faces {
        write!(w, "f")?;
        for &o in f {
            write!(w, " {}/{}", lod.uv.xref[o as usize] + 1, o + 1)?;
        }
        writeln!(w)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_stands_on_the_floor() {
        let p = Placement::standing(([-1.0, 2.0, 4.0], [3.0, 6.0, 6.0]), 1.8);
        let foot = p.apply([1.0, 2.0, 5.0]);
        let head = p.apply([1.0, 6.0, 5.0]);
        assert!(foot.iter().all(|c| c.abs() < 1e-6), "{foot:?}");
        assert!((head[1] - 1.8).abs() < 1e-6);
        assert_eq!(padding_for(2048), 8);
        assert_eq!(padding_for(512), 4);
        // A turned prop: a quarter turn about y swaps x and z; it still stands at the origin.
        let pts = [[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
        let t = Placement::turned(&pts, crate::sheet::yaw(90.0), 1.0, 5.0);
        let a = t.apply([2.0, 1.0, 0.0]);
        assert!((a[0] - 5.0).abs() < 1e-5 && (a[1] - 1.0).abs() < 1e-5 && (a[2] + 1.0).abs() < 1e-5, "{a:?}");
        assert!((t.turn([1.0, 0.0, 0.0])[2] + 1.0).abs() < 1e-6);
    }
}
