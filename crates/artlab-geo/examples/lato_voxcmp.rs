//! Checking LATO.2 (docs/game-ready.md#triangles-with-lato2): our 64³ scaffold against the LATO.2 demo Space's conditioning voxels.
//! `lato_voxcmp MESH.glb SPACE_VOXELS_PREVIEW.glb [SHIFT_X SHIFT_Y SHIFT_Z]` compares the grid corners of the exposed
//! voxel faces (the preview stores only those, at `corner / 64 - 0.5`), optionally with our voxels shifted.
use std::collections::BTreeSet;

use anyhow::Result;
use artlab_geo::glb::Glb;
use artlab_geo::lato;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = Glb::read(std::path::Path::new(&a[1]))?.textured_mesh()?;
    let p = lato::prepare(&m.positions, &m.triangles).unwrap();
    let shift: [i32; 3] = std::array::from_fn(|k| a.get(3 + k).and_then(|s| s.parse().ok()).unwrap_or(0));
    let ours: BTreeSet<[i32; 3]> = p.active.iter().map(|v| std::array::from_fn(|k| v[k] + shift[k])).collect();

    let space = Glb::read(std::path::Path::new(&a[2]))?;
    let pos = space.read_vec3(0)?;
    let theirs: BTreeSet<[i32; 3]> = pos.iter().map(|q| q.map(|x| ((x as f64 + 0.5) * 64.0).round() as i32)).collect();

    // Exposed-face corners of our voxel set (mesh_preview.voxel_surface).
    let mut corners = BTreeSet::new();
    for v in &ours {
        for axis in 0..3 {
            for side in [0, 1] {
                let mut n = *v;
                n[axis] += 2 * side - 1;
                if ours.contains(&n) {
                    continue;
                }
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                for (cu, cw) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                    let mut c = *v;
                    c[axis] += side;
                    c[u] += cu;
                    c[w] += cw;
                    corners.insert(c);
                }
            }
        }
    }
    let both = corners.intersection(&theirs).count();
    println!(
        "ours: {} voxels, {} corners; space: {} corners; shared {} ({:.1} % of ours, {:.1} % of theirs)",
        ours.len(),
        corners.len(),
        theirs.len(),
        both,
        100.0 * both as f64 / corners.len() as f64,
        100.0 * both as f64 / theirs.len() as f64
    );
    Ok(())
}
