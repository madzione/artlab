//! Refine detail (docs/model-and-refine.md#hi3d): Hi3D's refined mesh comes back centred on its vertex mean and scaled to radius 1.
//! It is put back into the coarse model's frame (a uniform scale and an offset, fitted to the coarse surface) and
//! textured from the coarse model: xatlas UVs, then the same bake Game-ready uses (colour and metal/roughness only;
//! the coarse model's normals would fight the new geometry). Pixel Match stays where it is, on the Game-ready LODs.
use anyhow::{Result, ensure};

use crate::bake::{BakeOptions, Baked, LowMesh, bake};
use crate::gameready::Source;
use crate::mesh::{PolyMesh, V3};

/// How the refined mesh was placed: p' = scale * p + offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub scale: f32,
    pub offset: V3,
    /// RMS distance of the kept samples to the coarse surface, as a share of the coarse model's extent.
    pub residual: f32,
}

fn bbox(p: &[V3]) -> (V3, V3) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in p {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    (lo, hi)
}

/// Fits scale and offset (no turn: Hi3D keeps the axes) so the refined surface lies on the coarse one, and applies it.
/// Start: the bounding boxes matched (mean of the per-axis size ratios). Then a few rounds of closest points on the
/// coarse surface and the least-squares scale and offset, the farthest 10 % of the samples ignored (inner sheets,
/// details Hi3D added).
pub fn fit_into(positions: &mut [V3], src: &Source) -> Fit {
    let (rlo, rhi) = bbox(positions);
    let (clo, chi) = src.bounds;
    let mut s = (0..3).map(|k| (chi[k] - clo[k]) / (rhi[k] - rlo[k]).max(1e-9)).sum::<f32>() / 3.0;
    let mut t: V3 = std::array::from_fn(|k| 0.5 * (clo[k] + chi[k]) - s * 0.5 * (rlo[k] + rhi[k]));
    let stride = (positions.len() / 20_000).max(1);
    let samples: Vec<V3> = positions.iter().step_by(stride).copied().collect();
    let mut residual = 0.0;
    for _ in 0..8 {
        let mut pairs: Vec<(V3, V3, f32)> = samples
            .iter()
            .map(|p| {
                let x: V3 = std::array::from_fn(|k| s * p[k] + t[k]);
                let q = src.surface.closest(x);
                let d = (0..3).map(|k| (q[k] - x[k]).powi(2)).sum::<f32>();
                (*p, q, d)
            })
            .collect();
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
        pairs.truncate((pairs.len() * 9 / 10).max(1));
        let n = pairs.len() as f64;
        let pm: [f64; 3] = std::array::from_fn(|k| pairs.iter().map(|e| e.0[k] as f64).sum::<f64>() / n);
        let qm: [f64; 3] = std::array::from_fn(|k| pairs.iter().map(|e| e.1[k] as f64).sum::<f64>() / n);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (p, q, _) in &pairs {
            for k in 0..3 {
                num += (p[k] as f64 - pm[k]) * (q[k] as f64 - qm[k]);
                den += (p[k] as f64 - pm[k]).powi(2);
            }
        }
        if den > 0.0 {
            s = (num / den) as f32;
        }
        t = std::array::from_fn(|k| (qm[k] - s as f64 * pm[k]) as f32);
        residual = (pairs.iter().map(|e| e.2 as f64).sum::<f64>() / n).sqrt() as f32 / src.extent.max(1e-9);
    }
    for p in positions.iter_mut() {
        for k in 0..3 {
            p[k] = s * p[k] + t[k];
        }
    }
    Fit { scale: s, offset: t, residual }
}

/// A group per face from a grid over the bounding box (by the face's first vertex), so xatlas charts the cells in
/// parallel; the extra seams follow the cell borders.
pub fn grid_groups(mesh: &PolyMesh, cells: [u32; 3]) -> Vec<u32> {
    let (lo, hi) = bbox(&mesh.positions);
    mesh.faces
        .iter()
        .map(|f| {
            let p = mesh.positions[f[0] as usize];
            let c: [u32; 3] = std::array::from_fn(|k| {
                let t = (p[k] - lo[k]) / (hi[k] - lo[k]).max(1e-9);
                ((t * cells[k] as f32) as u32).min(cells[k] - 1)
            });
            (c[0] * cells[1] + c[1]) * cells[2] + c[2]
        })
        .collect()
}

/// Faces per group at most in `balanced_groups`: about 48 groups on a 1 M-face mesh, four per thread on 12 threads.
pub const GROUP_FACES: usize = 20_000;

/// One group id per face, from boxes split at the median of the faces' first corners along their longest side until
/// each holds at most `max_faces`. xatlas charts each group on one thread, so a grid's crowded cell (a bowl of
/// noodles, a face) kept one thread busy for minutes while the rest waited (docs/model-and-refine.md#the-chain).
pub fn balanced_groups(mesh: &PolyMesh, max_faces: usize) -> Vec<u32> {
    fn split(idx: &mut [u32], at: &[V3], max: usize, next: &mut u32, out: &mut [u32]) {
        if idx.len() <= max {
            idx.iter().for_each(|&f| out[f as usize] = *next);
            *next += 1;
            return;
        }
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &f in idx.iter() {
            for k in 0..3 {
                lo[k] = lo[k].min(at[f as usize][k]);
                hi[k] = hi[k].max(at[f as usize][k]);
            }
        }
        let k = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap();
        let mid = idx.len() / 2;
        idx.select_nth_unstable_by(mid, |&a, &b| at[a as usize][k].total_cmp(&at[b as usize][k]));
        let (a, b) = idx.split_at_mut(mid);
        split(a, at, max, next, out);
        split(b, at, max, next, out);
    }
    let at: Vec<V3> = mesh.faces.iter().map(|f| mesh.positions[f[0] as usize]).collect();
    let mut idx: Vec<u32> = (0..mesh.faces.len() as u32).collect();
    let mut out = vec![0u32; mesh.faces.len()];
    split(&mut idx, &at, max_faces.max(1), &mut 0, &mut out);
    out
}

/// Texels between the refined mesh's charts. Hi3D's surface is fine and noisy (hair strands), so xatlas makes tens of
/// thousands of small charts (38k on a 1 M-face character). Each takes at least (1 + 2·padding + 1)² texels, so the
/// usual padding (8 at 2048, 16 at 4096, `padding_for`) would fill the atlas with gutter: 2048 asked, 5502 made,
/// every chart 2.7× smaller once squeezed into the texture (docs/model-and-refine.md#unwrapping-large-meshes). 2 keeps a gutter for the
/// bake's dilation.
pub const PADDING: u32 = 2;

/// Texture size for a refined model: the coarse model's own (Pixal3D paints 4096 at full detail), 2048 to 4096.
pub fn texture_size(src: &Source) -> u32 {
    let coarse = src.high.base_color.as_ref().map_or(2048, |img| img.width().max(img.height()));
    coarse.next_power_of_two().clamp(2048, 4096)
}

/// How the refined mesh was unwrapped, for the log and the record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atlas {
    pub size: u32,
    pub charts: u32,
    /// xatlas' atlas after packing, and its first try (larger than `size` when the charts were packed again smaller).
    pub packed: (u32, u32),
    pub first: (u32, u32),
    pub packs: u32,
}

/// UVs for a fine mesh (a refine's, or VecShape → Direct3D-V3's), charted in parallel over a grid of cells, for a
/// `size`² texture; normals are the mesh's own, tangents not made yet.
pub fn unwrap(mesh: &PolyMesh, size: u32) -> Result<(LowMesh, Atlas)> {
    ensure!(!mesh.faces.is_empty(), "the mesh has no faces");
    let groups = balanced_groups(mesh, GROUP_FACES);
    let uv = artlab_xatlas::unwrap_grouped(
        &mesh.positions,
        &mesh.faces,
        Some(&groups),
        artlab_xatlas::Options { resolution: size, padding: PADDING, ..Default::default() },
    )
    .map_err(anyhow::Error::msg)?;
    let atlas = Atlas { size, charts: uv.charts, packed: (uv.width, uv.height), first: uv.first_size, packs: uv.packs };
    let nrm = mesh.vertex_normals();
    let low = LowMesh {
        positions: uv.xref.iter().map(|&i| mesh.positions[i as usize]).collect(),
        normals: uv.xref.iter().map(|&i| nrm[i as usize]).collect(),
        uvs: uv.uv.clone(),
        triangles: uv.triangles(),
        tangents: vec![],
    };
    Ok((low, atlas))
}

/// UVs for the refined mesh and its colour / metal-roughness baked from the coarse model at `size`².
pub fn texture(mesh: &PolyMesh, src: &Source, size: u32) -> Result<(LowMesh, Baked, Atlas)> {
    ensure!(!mesh.faces.is_empty(), "the refined mesh has no faces");
    let (mut low, atlas) = unwrap(mesh, size)?;
    // the bake also fills a normal map from the tangents (not used here, but it needs them)
    ensure!(low.compute_tangents(), "tangent generation failed");
    let baked = bake(&low, &src.high, &src.surface, src.extent, &BakeOptions { size, dilate: 16, ..Default::default() });
    Ok((low, baked, atlas))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_groups_split_crowds() {
        // a dense cluster of 9,000 faces at one corner and 1,000 spread out: no group above the limit, and the
        // cluster spread over several groups (a 4×3×2 grid put it in one cell)
        let mut pos = vec![];
        let mut faces = vec![];
        for i in 0..10_000u32 {
            let t = i as f32;
            let p = if i < 9_000 {
                [0.001 * (t % 30.0), 0.001 * (t / 30.0 % 30.0), 0.001 * (t / 900.0)]
            } else {
                [t / 10_000.0, (t * 0.37) % 1.0, (t * 0.71) % 1.0]
            };
            let k = pos.len() as u32;
            pos.extend([p, [p[0] + 1e-4, p[1], p[2]], [p[0], p[1] + 1e-4, p[2]]]);
            faces.push(vec![k, k + 1, k + 2]);
        }
        let m = PolyMesh { positions: pos, faces };
        let g = balanced_groups(&m, 1_000);
        let n = *g.iter().max().unwrap() as usize + 1;
        let mut count = vec![0; n];
        g.iter().for_each(|&i| count[i as usize] += 1);
        assert!(count.iter().all(|&c| c <= 1_000), "{count:?}");
        assert!(n >= 10 && n <= 16, "{n} groups");
        let crowded: std::collections::HashSet<u32> = g[..9_000].iter().copied().collect();
        assert!(crowded.len() >= 8);
    }

    #[test]
    fn fit_undoes_a_scale_and_offset() {
        // a closed box as the "coarse" model, the same box shrunk and moved as the "refined" one
        let c: Vec<V3> = (0..8).map(|i| [(i & 1) as f32 * 2.0, ((i >> 1) & 1) as f32 * 3.0, ((i >> 2) & 1) as f32]).collect();
        let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        let tris: Vec<[u32; 3]> = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
        let glb = crate::glb::Glb::from_textured(crate::glb::TexturedGlb {
            name: "box",
            positions: &c,
            normals: &vec![[0.0, 1.0, 0.0]; 8],
            tangents: None,
            uvs: &vec![[0.0, 0.0]; 8],
            indices: &tris.iter().flatten().copied().collect::<Vec<u32>>(),
            base_color: None,
            metal_rough: None,
            normal_map: None,
            metallic: 0.0,
            roughness: 1.0,
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("box.glb");
        glb.write(&path).unwrap();
        let src = Source::load(&path).unwrap();
        // dense points on the box surface, then shrunk by 0.4 and moved
        let mut pts = vec![];
        for i in 0..=20 {
            for j in 0..=20 {
                let (u, v) = (i as f32 / 20.0, j as f32 / 20.0);
                pts.extend([
                    [u * 2.0, v * 3.0, 0.0],
                    [u * 2.0, v * 3.0, 1.0],
                    [0.0, u * 3.0, v],
                    [2.0, u * 3.0, v],
                    [u * 2.0, 0.0, v],
                    [u * 2.0, 3.0, v],
                ]);
            }
        }
        let mut moved: Vec<V3> = pts.iter().map(|p| [p[0] * 0.4 + 5.0, p[1] * 0.4 - 1.0, p[2] * 0.4 + 2.0]).collect();
        let fit = fit_into(&mut moved, &src);
        assert!((fit.scale - 2.5).abs() < 0.01, "scale {}", fit.scale);
        for (a, b) in moved.iter().zip(&pts) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 0.01, "{a:?} vs {b:?}");
            }
        }
        assert!(fit.residual < 1e-3);
    }
}
