//! For docs/model-and-refine.md#hi3d: how many voxels and transformer tokens Hi3D's three passes would see for a mesh.
//! `hi3d_vox MESH.glb...` — surface voxelisation like Hi3D's `adaptive_vox` (triangle/box overlap, 3-voxel margin,
//! the grid shrinks by 0.95 until the budget fits), then the transformer's 2× patching (`SparseDownsample(2)`).
//! The input mesh stands in for each pass's previous output, which has the same outline.
use std::collections::HashSet;

use anyhow::Result;
use artlab_geo::glb::Glb;
use artlab_geo::mesh::{V3, cross, dot, sub};

const PASSES: [(usize, usize); 3] = [(64, 80_000), (128, 90_000), (192, 110_000)];

fn axis_overlaps(v: &[V3; 3], a: V3) -> bool {
    let p = [dot(v[0], a), dot(v[1], a), dot(v[2], a)];
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    let r = 0.5 * (a[0].abs() + a[1].abs() + a[2].abs());
    lo <= r && hi >= -r
}

/// Akenine-Möller triangle / box test against the unit voxel centred at the origin (`v` already relative to it).
fn tri_box(v: &[V3; 3]) -> bool {
    for k in 0..3 {
        if v[0][k].min(v[1][k]).min(v[2][k]) > 0.5 || v[0][k].max(v[1][k]).max(v[2][k]) < -0.5 {
            return false;
        }
    }
    let e = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
    for ei in e {
        for k in 0..3 {
            let mut u = [0.0; 3];
            u[k] = 1.0;
            if !axis_overlaps(v, cross(u, ei)) {
                return false;
            }
        }
    }
    let n = cross(e[0], e[1]);
    let d = dot(n, v[0]);
    d.abs() <= 0.5 * (n[0].abs() + n[1].abs() + n[2].abs())
}

fn voxelize(pos: &[V3], tris: &[[u32; 3]], res: usize) -> HashSet<[i32; 3]> {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pos {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let range = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
    let s = (res as f32 - 6.0) / range;
    let to_vox = |p: V3| -> V3 { std::array::from_fn(|k| (p[k] - 0.5 * (lo[k] + hi[k])) * s + res as f32 / 2.0) };
    let mut out = HashSet::new();
    for t in tris {
        let v: [V3; 3] = std::array::from_fn(|i| to_vox(pos[t[i] as usize]));
        let mut a = [0i32; 3];
        let mut b = [0i32; 3];
        for k in 0..3 {
            a[k] = v[0][k].min(v[1][k]).min(v[2][k]).floor() as i32;
            b[k] = v[0][k].max(v[1][k]).max(v[2][k]).floor() as i32;
        }
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    let c = [x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5];
                    let rel = [sub(v[0], c), sub(v[1], c), sub(v[2], c)];
                    if tri_box(&rel) {
                        out.insert([x, y, z]);
                    }
                }
            }
        }
    }
    out
}

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let m = Glb::read(std::path::Path::new(&path))?.textured_mesh()?;
        println!("{path}: {} triangles", m.triangles.len());
        for (res, budget) in PASSES {
            let mut scale = 1.0f32;
            loop {
                let cur = (res as f32 * scale) as usize;
                let vox = voxelize(&m.positions, &m.triangles, cur);
                if vox.len() <= budget {
                    let tokens: HashSet<[i32; 3]> = vox.iter().map(|c| c.map(|x| x.div_euclid(2))).collect();
                    println!(
                        "  pass {res:>3}: grid {cur:>3}, {:>7} voxels (budget {budget}), {:>6} transformer tokens",
                        vox.len(),
                        tokens.len()
                    );
                    break;
                }
                scale *= 0.95;
            }
        }
    }
    Ok(())
}
