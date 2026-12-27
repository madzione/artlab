//! `uvdiag MODEL.glb [size] [padding]`: re-unwrap a model's mesh the way Refine detail does (welded, 4×3×2 groups, padding
//! `refine::PADDING`) and print xatlas' atlas size before and after fitting it to `size`
//! (docs/model-and-refine.md#unwrapping-large-meshes).
use artlab_geo::glb::Glb;
use artlab_geo::mesh::PolyMesh;
use std::path::Path;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let size: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let padding: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(artlab_geo::refine::PADDING);
    let m = Glb::read(Path::new(&a[1]))?.textured_mesh()?;
    let mut pm = PolyMesh::from_triangles(m.positions, &m.triangles);
    pm.weld(1e-7);
    let (lo, hi) = pm.positions.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(l, h), p| {
        (std::array::from_fn(|k| l[k].min(p[k])), std::array::from_fn(|k| h[k].max(p[k])))
    });
    let groups: Vec<u32> = pm
        .faces
        .iter()
        .map(|f| {
            let p = pm.positions[f[0] as usize];
            let cells = [4u32, 3, 2];
            let c: [u32; 3] =
                std::array::from_fn(|k| (((p[k] - lo[k]) / (hi[k] - lo[k]).max(1e-9) * cells[k] as f32) as u32).min(cells[k] - 1));
            (c[0] * cells[1] + c[1]) * cells[2] + c[2]
        })
        .collect();
    let t = std::time::Instant::now();
    let u = artlab_xatlas::unwrap_grouped(
        &pm.positions,
        &pm.faces,
        Some(&groups),
        artlab_xatlas::Options { resolution: size, padding, ..Default::default() },
    )
    .map_err(anyhow::Error::msg)?;
    println!(
        "faces {} | resolution {size} padding {padding} -> atlas {}x{} (first {}x{}, {} packs), charts {}, utilization {:.3}, ignored {} ({:.1}s)",
        pm.faces.len(),
        u.width,
        u.height,
        u.first_size.0,
        u.first_size.1,
        u.packs,
        u.charts,
        u.utilization,
        u.ignored_faces,
        t.elapsed().as_secs_f32()
    );
    Ok(())
}
