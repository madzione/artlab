//! `uvgroups MODEL.glb [SIZE] [grid]`: how long the grouped xatlas unwrap takes on a model's welded mesh, with the 4×3×2 grid
//! and with groups balanced by face count (docs/model-and-refine.md#the-chain, the slow UVs of the d3v3 Model engine).
use artlab_geo::glb::Glb;
use artlab_geo::mesh::PolyMesh;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = Glb::read(std::path::Path::new(&a[1])).unwrap().textured_mesh().unwrap();
    let mut pm = PolyMesh::from_triangles(m.positions, &m.triangles);
    pm.weld(1e-6);
    let size: u32 = a.get(2).map_or(4096, |s| s.parse().unwrap());
    println!("{} faces, {} vertices", pm.faces.len(), pm.positions.len());
    let grid = a.get(3).is_some_and(|s| s == "grid");
    for (name, groups) in [if grid {
        ("grid 4x3x2", artlab_geo::refine::grid_groups(&pm, [4, 3, 2]))
    } else {
        ("balanced", artlab_geo::refine::balanced_groups(&pm, artlab_geo::refine::GROUP_FACES))
    }] {
        let n = groups.iter().max().map_or(0, |g| g + 1);
        let mut count = vec![0usize; n as usize];
        groups.iter().for_each(|&g| count[g as usize] += 1);
        let t = std::time::Instant::now();
        let uv = artlab_xatlas::unwrap_grouped(
            &pm.positions,
            &pm.faces,
            Some(&groups),
            artlab_xatlas::Options { resolution: size, padding: artlab_geo::refine::PADDING, ..Default::default() },
        )
        .unwrap();
        println!(
            "{name}: {n} groups (largest {} faces): {:.1} s, {} charts, {}x{} after {} pack(s)",
            count.iter().max().unwrap(),
            t.elapsed().as_secs_f32(),
            uv.charts,
            uv.width,
            uv.height,
            uv.packs
        );
    }
}
