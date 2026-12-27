//! `glb2obj IN.glb OUT.obj`: the GLB's triangles as a plain OBJ (positions only), e.g. as hi3d-cli input (docs/model-and-refine.md#hi3d).
use anyhow::Result;
use artlab_geo::glb::Glb;
use artlab_geo::mesh::PolyMesh;
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = Glb::read(std::path::Path::new(&a[1]))?.textured_mesh()?;
    PolyMesh::from_triangles(m.positions, &m.triangles).write_obj(std::path::Path::new(&a[2]))?;
    Ok(())
}
