//! Watertight voxel remesh without Blender: a narrow-band unsigned distance around the surface,
//! a flood fill from outside to tell inside from outside (which seals cracks and gaps narrower
//! than a voxel), then surface nets. The same idea as Blender's voxel remesh: a quad
//! remesher needs one closed surface.

use std::collections::VecDeque;

use fast_surface_nets::{SurfaceNetsBuffer, surface_nets};
use ndshape::{RuntimeShape, Shape};

use crate::mesh::{PolyMesh, V3, add, dot, len, scale, sub};

/// Closest point on triangle (a, b, c) to p (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let den = d1 - d3;
        return if den.abs() > 1e-20 { add(a, scale(ab, d1 / den)) } else { a };
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let den = d2 - d6;
        return if den.abs() > 1e-20 { add(a, scale(ac, d2 / den)) } else { a };
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        return if den.abs() > 1e-20 { add(b, scale(sub(c, b), (d4 - d3) / den)) } else { b };
    }
    let sum = va + vb + vc;
    if sum.abs() <= 1e-20 {
        return a;
    }
    let denom = 1.0 / sum;
    add(a, add(scale(ab, vb * denom), scale(ac, vc * denom)))
}

#[derive(Debug, Clone)]
pub struct RemeshReport {
    pub voxel: f32,
    pub dims: [u32; 3],
    pub triangles: usize,
    pub dropped_components: usize,
}

/// Rebuild `positions`/`tris` as one closed surface at `voxel` size (world units).
/// Components smaller than `keep_fraction` of the largest are dropped (floating debris).
pub fn voxel_remesh(positions: &[V3], tris: &[[u32; 3]], voxel: f32, keep_fraction: f32) -> (PolyMesh, RemeshReport) {
    if positions.is_empty() || tris.is_empty() || !voxel.is_finite() || voxel <= 0.0 {
        return (PolyMesh { positions: vec![], faces: vec![] }, RemeshReport { voxel, dims: [0; 3], triangles: 0, dropped_components: 0 });
    }
    let h = voxel;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let pad = 3.0;
    let origin = [lo[0] - pad * h, lo[1] - pad * h, lo[2] - pad * h];
    let dims: [u32; 3] = std::array::from_fn(|k| (((hi[k] - lo[k]) / h).ceil() + 2.0 * pad + 1.0) as u32);
    let shape = RuntimeShape::<u32, 3>::new(dims);
    let n = shape.size() as usize;
    let far = 4.0 * h;
    let mut dist = vec![far; n];
    let centre = |x: u32, y: u32, z: u32| [origin[0] + x as f32 * h, origin[1] + y as f32 * h, origin[2] + z as f32 * h];
    let band = 1.5 * h;

    // 1. Unsigned distance in a band around every triangle.
    for t in tris {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let mut tlo = [0u32; 3];
        let mut thi = [0u32; 3];
        for k in 0..3 {
            let mn = a[k].min(b[k]).min(c[k]) - band;
            let mx = a[k].max(b[k]).max(c[k]) + band;
            tlo[k] = (((mn - origin[k]) / h).floor().max(0.0)) as u32;
            thi[k] = (((mx - origin[k]) / h).ceil() as u32).min(dims[k] - 1);
        }
        for z in tlo[2]..=thi[2] {
            for y in tlo[1]..=thi[1] {
                for x in tlo[0]..=thi[0] {
                    let p = centre(x, y, z);
                    let d = len(sub(p, closest_on_triangle(p, a, b, c)));
                    let i = shape.linearize([x, y, z]) as usize;
                    if d < dist[i] {
                        dist[i] = d;
                    }
                }
            }
        }
    }

    // 2. Outside = reachable from the corner without passing within a voxel of the surface. A full
    //    voxel (not half) makes paper-thin parts at least two voxels thick, which surface nets needs
    //    to stay manifold; the clean-up later projects the final mesh back onto the true surface.
    let block = 1.0 * h;
    let mut outside = vec![false; n];
    let mut q = VecDeque::new();
    outside[0] = true;
    q.push_back(0u32);
    while let Some(i) = q.pop_front() {
        let [x, y, z] = shape.delinearize(i);
        let nb = [
            (x > 0).then(|| [x - 1, y, z]),
            (x + 1 < dims[0]).then(|| [x + 1, y, z]),
            (y > 0).then(|| [x, y - 1, z]),
            (y + 1 < dims[1]).then(|| [x, y + 1, z]),
            (z > 0).then(|| [x, y, z - 1]),
            (z + 1 < dims[2]).then(|| [x, y, z + 1]),
        ];
        for c in nb.into_iter().flatten() {
            let j = shape.linearize(c) as usize;
            if !outside[j] && dist[j] > block {
                outside[j] = true;
                q.push_back(j as u32);
            }
        }
    }

    // 3. Signed distance and surface nets.
    let sdf: Vec<f32> = (0..n).map(|i| if outside[i] { dist[i] } else { -dist[i] }).collect();
    let mut buf = SurfaceNetsBuffer::default();
    surface_nets(&sdf, &shape, [0; 3], [dims[0] - 1, dims[1] - 1, dims[2] - 1], &mut buf);
    let positions: Vec<V3> = buf.positions.iter().map(|p| add(origin, scale(*p, h))).collect();
    let tris: Vec<[u32; 3]> = buf.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let mut mesh = PolyMesh::from_triangles(positions, &tris);

    // 4. Keep the substantial pieces only.
    let comps = mesh.components();
    let biggest = comps.first().map(|c| c.len()).unwrap_or(0);
    let keep: Vec<usize> = comps.iter().filter(|c| c.len() as f32 >= keep_fraction * biggest as f32).flatten().copied().collect();
    let dropped = comps.len() - comps.iter().filter(|c| c.len() as f32 >= keep_fraction * biggest as f32).count();
    let mut faces: Vec<Vec<u32>> = keep.into_iter().map(|f| mesh.faces[f].clone()).collect();
    faces.sort();
    mesh.faces = faces;
    mesh.compact();
    // 5. Surface nets isn't guaranteed manifold in ambiguous voxel configurations: drop faces on
    //    non-manifold edges and close the small holes that leaves.
    crate::cleanup::clean(&mut mesh, f32::INFINITY, keep_fraction);
    let report = RemeshReport { voxel: h, dims, triangles: mesh.faces.len(), dropped_components: dropped };
    (mesh, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::health;

    #[test]
    fn closest_point_regions() {
        let (a, b, c) = ([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]);
        let q = closest_on_triangle([0.2, 0.2, 1.0], a, b, c);
        assert!(len(sub(q, [0.2, 0.2, 0.0])) < 1e-6);
        assert_eq!(closest_on_triangle([-1.0, -1.0, 0.0], a, b, c), a);
        assert_eq!(closest_on_triangle([0.5, -1.0, 0.0], a, b, c), [0.5, 0.0, 0.0]);
    }

    /// An open box (a cube missing its top) still remeshes into one closed surface.
    #[test]
    fn open_box_becomes_watertight() {
        let p: Vec<V3> =
            vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
        // bottom (z=0) and four sides; no top
        let quads = [[0, 3, 2, 1], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let tris: Vec<[u32; 3]> = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
        let (m, r) = voxel_remesh(&p, &tris, 0.05, 0.02);
        let h = health(&m);
        assert!(r.triangles > 100);
        assert_eq!(h.boundary_edges, 0, "{h:?}");
        assert_eq!(h.nonmanifold_edges, 0, "{h:?}");
    }
}
