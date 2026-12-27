//! `refine_texture COARSE.glb REFINED.obj|REFINED.glb OUT.glb [size]` (size: the coarse model's texture, 2048..4096): Refine detail's
//! geometry half (docs/model-and-refine.md#hi3d) on its own: fit the refined mesh into the coarse model's frame, unwrap, bake its texture
//! from the coarse model, write a GLB.
use anyhow::Result;
use artlab_geo::gameready::Source;
use artlab_geo::glb::{Glb, TexturedGlb};
use artlab_geo::mesh::PolyMesh;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let size_arg: Option<u32> = a.get(4).and_then(|s| s.parse().ok());
    let t = Instant::now();
    let src = Source::load(Path::new(&a[1]))?;
    // a refined model's GLB works too: its vertices are split along the old UV seams, so weld them first
    let mut m = if a[2].ends_with(".glb") {
        let t = Glb::read(Path::new(&a[2]))?.textured_mesh()?;
        let mut m = PolyMesh::from_triangles(t.positions, &t.triangles);
        m.weld(1e-7);
        m
    } else {
        PolyMesh::read_obj(Path::new(&a[2]))?
    };
    println!("loaded {} coarse / {} refined faces in {:.1}s", src.high.triangles.len(), m.faces.len(), t.elapsed().as_secs_f32());
    let fit = artlab_geo::refine::fit_into(&mut m.positions, &src);
    println!("fit {fit:?} at {:.1}s", t.elapsed().as_secs_f32());
    let size = size_arg.unwrap_or_else(|| artlab_geo::refine::texture_size(&src));
    let (low, baked, atlas) = artlab_geo::refine::texture(&m, &src, size)?;
    println!(
        "unwrapped + baked ({} vertices, misses {:.3}, {atlas:?}) at {:.1}s",
        low.positions.len(),
        baked.misses,
        t.elapsed().as_secs_f32()
    );
    let jpeg = |img: image::DynamicImage| -> Result<artlab_geo::glb::EmbeddedImage> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(&img.to_rgb8())?;
        Ok(artlab_geo::glb::EmbeddedImage { bytes: out.into_inner(), mime: "image/jpeg" })
    };
    let idx: Vec<u32> = low.triangles.iter().flatten().copied().collect();
    Glb::from_textured(TexturedGlb {
        name: "model",
        positions: &low.positions,
        normals: &low.normals,
        tangents: None,
        uvs: &low.uvs,
        indices: &idx,
        base_color: Some(jpeg(image::DynamicImage::ImageRgba8(baked.base_color))?),
        metal_rough: Some(jpeg(image::DynamicImage::ImageRgb8(baked.metal_rough))?),
        normal_map: None,
        metallic: 1.0,
        roughness: 1.0,
    })
    .write(Path::new(&a[3]))?;
    println!("written at {:.1}s", t.elapsed().as_secs_f32());
    Ok(())
}
