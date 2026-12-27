//! Split a prop sheet's model and print what was found (docs/props-and-painting.md#prop-sheets).
//!
//!     cargo run --release -p artlab-geo --example sheet -- SHEET.glb [OUT_DIR]
//!
//! With OUT_DIR, writes each prop stood up at the origin as `<name>.glb` (colour only).

use std::collections::HashMap;
use std::path::PathBuf;

use artlab_geo::gameready::Placement;
use artlab_geo::glb::{Glb, TexturedGlb};
use artlab_geo::sheet;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src = PathBuf::from(args.first().expect("usage: sheet SHEET.glb [OUT_DIR]"));
    let out = args.get(1).map(PathBuf::from);
    let glb = Glb::read(&src)?;
    let mesh = glb.textured_mesh()?;
    let images = glb.material_images()?;
    let t = std::time::Instant::now();
    let split = sheet::split(&mesh, &[], &HashMap::new(), true);
    println!(
        "{} triangles, {} loose parts, {} crumbs, {} props in {:.1}s",
        mesh.triangles.len(),
        split.loose_parts,
        split.crumbs,
        split.props.len(),
        t.elapsed().as_secs_f32()
    );
    for p in &split.props {
        println!(
            "{:<10} {:>7} tris  tilt ({:+5.1}, {:+5.1})  yaw {:+6.2} gain {:.3}{}",
            p.name,
            p.triangles.len(),
            p.tilt.0,
            p.tilt.1,
            p.yaw,
            p.yaw_gain,
            if p.yaw_tie { "  TIE" } else { "" }
        );
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir)?;
            let pm = sheet::prop_mesh(&mesh, p);
            let place = Placement::turned(&pm.positions, p.rotation(), 1.0, 0.0);
            let pos: Vec<_> = pm.positions.iter().map(|&q| place.apply(q)).collect();
            let nrm: Vec<_> = pm.normals.iter().map(|&d| place.turn(d)).collect();
            let idx: Vec<u32> = pm.triangles.iter().flatten().copied().collect();
            Glb::from_textured(TexturedGlb {
                name: &p.name,
                positions: &pos,
                normals: &nrm,
                tangents: None,
                uvs: &pm.uvs,
                indices: &idx,
                base_color: images.base_color.clone(),
                metal_rough: None,
                normal_map: None,
                metallic: 0.0,
                roughness: 0.8,
            })
            .write(&dir.join(format!("{}.glb", p.name)))?;
        }
    }
    Ok(())
}
