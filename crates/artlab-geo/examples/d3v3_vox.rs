//! For docs/model-and-refine.md#vecshape--direct3d-v3: how many tokens Direct3D-V3's three stages would see for a coarse mesh.
//! `d3v3_vox MESH.glb...` — a re-implementation of upstream's `mesh_patches` + `cudavoxelize`: the mesh is centred and
//! scaled so its longest side spans 1.9, halved into the [-0.5, 0.5] cube, every voxel of the `res`³ grid (pitch
//! 1/(res−1)) that a triangle touches is set, each set voxel also marks its +1 neighbour on every axis, and each
//! occupied 8³ patch is one transformer token. Above the 150,000-token cap upstream shrinks the mesh by 0.99 until
//! it fits; this prints the shrink too.
use std::collections::HashSet;

use anyhow::Result;
use artlab_geo::glb::Glb;
use artlab_geo::mesh::{V3, cross, dot, sub};

const STAGES: [usize; 3] = [512, 1024, 1536];
const PATCH: i32 = 8;
const MAX_TOKENS: usize = 150_000;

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

/// Occupied patches at grid `res` for the mesh scaled by `scale` (1.0 = upstream's first try).
fn patches(pos: &[V3], tris: &[[u32; 3]], res: usize, scale: f32) -> (usize, HashSet<[i32; 3]>) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pos {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
    let n1 = (res - 1) as f32;
    // world → [-0.5, 0.5] (upstream: centred, × 1.9 / extent, × scale, × 0.5) → voxel units, voxel i = [i, i+1].
    let to_vox = |p: V3| -> V3 { std::array::from_fn(|k| ((p[k] - 0.5 * (lo[k] + hi[k])) * (0.95 / extent) * scale + 0.5) * n1) };
    let max = res as i32 - 1;
    let mut voxels = HashSet::new();
    for t in tris {
        let v: [V3; 3] = std::array::from_fn(|i| to_vox(pos[t[i] as usize]));
        let a: [i32; 3] = std::array::from_fn(|k| (v[0][k].min(v[1][k]).min(v[2][k]).floor() as i32).max(0));
        let b: [i32; 3] = std::array::from_fn(|k| (v[0][k].max(v[1][k]).max(v[2][k]).floor() as i32).min(max));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    let c = [x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5];
                    if tri_box(&[sub(v[0], c), sub(v[1], c), sub(v[2], c)]) {
                        voxels.insert([x, y, z]);
                    }
                }
            }
        }
    }
    let mut out = HashSet::new();
    for p in &voxels {
        let lo = p.map(|c| c / PATCH);
        let hi = p.map(|c| (c + 1).min(max) / PATCH);
        for m in 0..8 {
            out.insert(std::array::from_fn(|k| if m >> k & 1 == 0 { lo[k] } else { hi[k] }));
        }
    }
    (voxels.len(), out)
}

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let m = Glb::read(std::path::Path::new(&path))?.textured_mesh()?;
        println!("{path}: {} triangles", m.triangles.len());
        for res in STAGES {
            let mut scale = 1.0f32;
            loop {
                let (voxels, tokens) = patches(&m.positions, &m.triangles, res, scale);
                if tokens.len() <= MAX_TOKENS {
                    let sizes = window_sizes(&tokens, res as i32 / PATCH / 2);
                    println!(
                        "  {res:>4}: {voxels:>9} surface voxels, {:>7} tokens (scale {scale:.3}); window tokens: largest {}, \
                         sum of squares / tokens {:.0}",
                        tokens.len(),
                        sizes.iter().max().unwrap_or(&0),
                        sizes.iter().map(|&s| (s * s) as f64).sum::<f64>() / tokens.len().max(1) as f64
                    );
                    break;
                }
                scale *= 0.99;
            }
        }
    }
    Ok(())
}

/// Tokens per attention window (unshifted partition: windows of `w` patches per axis, half the patch grid).
fn window_sizes(tokens: &HashSet<[i32; 3]>, w: i32) -> Vec<usize> {
    let mut counts = std::collections::HashMap::<[i32; 3], usize>::new();
    for t in tokens {
        *counts.entry(t.map(|c| c / w)).or_default() += 1;
    }
    counts.into_values().collect()
}
