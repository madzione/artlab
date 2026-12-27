//! `uvtime MESH.obj [max_cost]`: how long xatlas takes on a mesh (docs/model-and-refine.md#hi3d, Refine detail).
use artlab_geo::mesh::PolyMesh;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = PolyMesh::read_obj(std::path::Path::new(&a[1])).unwrap();
    let mut o = artlab_xatlas::Options { resolution: 2048, padding: 8, ..Default::default() };
    if let Some(c) = a.get(2) {
        o.max_cost = c.parse().unwrap();
    }
    let t = std::time::Instant::now();
    let uv = artlab_xatlas::unwrap(&m.positions, &m.faces, o).unwrap();
    println!("{} faces: {:.1}s, {} vertices after the unwrap", m.faces.len(), t.elapsed().as_secs_f32(), uv.xref.len());
}
