//! Sizing LATO.2 (docs/game-ready.md#triangles-with-lato2): how many tokens LATO.2's stages would see for a mesh.
//! `lato_vox MESH.glb...` prints the clustered 1024³ vertex count and the active 64³ voxels (V-Flow's tokens).
use anyhow::Result;
use artlab_geo::glb::Glb;

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let m = Glb::read(std::path::Path::new(&path))?.textured_mesh()?;
        let t = std::time::Instant::now();
        let p = artlab_geo::lato::prepare(&m.positions, &m.triangles).ok_or_else(|| anyhow::anyhow!("empty mesh"))?;
        println!(
            "{path}: {} vertices, {} triangles -> {} clustered vertices, {} faces, {} active 64³ voxels ({:.1} s)",
            m.positions.len(),
            m.triangles.len(),
            p.cells.len(),
            p.faces.len(),
            p.active.len(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
