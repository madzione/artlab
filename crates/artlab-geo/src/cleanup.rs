//! Repair a remesher's output and pull it onto the original surface.
//!
//! AutoRemesher's quads are mostly clean, but a few faces come out broken: long "spike" edges
//! reaching across the model, small flaps on non-manifold edges, specks. This removes those,
//! fills the holes it leaves, then relaxes the quads and projects every vertex back onto the
//! high-detail surface, so the silhouette matches the original.

use std::collections::{HashMap, HashSet};

use parry3d::math::Vector;
use parry3d::shape::{CompositeShapeRef, TriMesh};

use crate::mesh::{PolyMesh, V3, add, dot, len, scale, sub};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CleanReport {
    pub long_edge_faces: usize,
    pub nonmanifold_faces: usize,
    pub small_component_faces: usize,
    pub holes_filled: usize,
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    v[mid]
}

/// Remove broken faces and fill the holes they leave. `long_factor`: an edge longer than this
/// times the median edge marks its faces as broken (4 works for AutoRemesher output).
pub fn clean(m: &mut PolyMesh, long_factor: f32, keep_fraction: f32) -> CleanReport {
    let mut r = remove_broken(m, long_factor, keep_fraction);
    r.holes_filled = fill_holes(m, 200);
    m.compact();
    r
}

/// [`clean`] without the hole filling, which needs consistently wound faces.
pub fn remove_broken(m: &mut PolyMesh, long_factor: f32, keep_fraction: f32) -> CleanReport {
    let mut r = CleanReport::default();
    // 1. Long-edge faces.
    let mut all_lens = Vec::with_capacity(m.faces.len() * 4);
    for f in &m.faces {
        for k in 0..f.len() {
            all_lens.push(len(sub(m.positions[f[k] as usize], m.positions[f[(k + 1) % f.len()] as usize])));
        }
    }
    let med = median(all_lens);
    let before = m.faces.len();
    let limit = med * long_factor;
    let positions = &m.positions;
    m.faces.retain(|f| (0..f.len()).all(|k| len(sub(positions[f[k] as usize], positions[f[(k + 1) % f.len()] as usize])) <= limit));
    r.long_edge_faces = before - m.faces.len();

    // 2. Faces on non-manifold edges (more than two faces share the edge), and degenerate faces.
    let all_distinct = |f: &[u32]| -> bool {
        if f.len() <= 8 {
            for i in 0..f.len() {
                for j in (i + 1)..f.len() {
                    if f[i] == f[j] {
                        return false;
                    }
                }
            }
            true
        } else {
            let distinct: HashSet<u32> = f.iter().copied().collect();
            distinct.len() == f.len()
        }
    };
    for _ in 0..3 {
        let eu = m.edge_use();
        let before = m.faces.len();
        m.faces.retain(|f| {
            all_distinct(f)
                && (0..f.len()).all(|k| {
                    let (a, b) = (f[k], f[(k + 1) % f.len()]);
                    eu[&(a.min(b), a.max(b))] <= 2
                })
        });
        r.nonmanifold_faces += before - m.faces.len();
        if before == m.faces.len() {
            break;
        }
    }

    // 2b. Faces with (almost) no area: they have no normal and break unwrapping.
    let min_area = med * med * 1e-3;
    let before = m.faces.len();
    let area = |m: &PolyMesh, f: &Vec<u32>| -> f32 {
        let p0 = m.positions[f[0] as usize];
        (1..f.len() - 1)
            .map(|i| len(crate::mesh::cross(sub(m.positions[f[i] as usize], p0), sub(m.positions[f[i + 1] as usize], p0))) * 0.5)
            .sum()
    };
    let faces: Vec<Vec<u32>> = m.faces.iter().filter(|f| area(m, f) > min_area).cloned().collect();
    m.faces = faces;
    r.nonmanifold_faces += before - m.faces.len();

    // 3. Small pieces.
    let comps = m.components();
    let biggest = comps.first().map(|c| c.len()).unwrap_or(0);
    let keep: HashSet<usize> = comps.iter().filter(|c| c.len() as f32 >= keep_fraction * biggest as f32).flatten().copied().collect();
    let before = m.faces.len();
    m.faces = m.faces.iter().enumerate().filter(|(i, _)| keep.contains(i)).map(|(_, f)| f.clone()).collect();
    r.small_component_faces = before - m.faces.len();
    r
}

/// Boundary loops, each as an ordered vertex list (orientation of the hole: reverse of the faces).
pub fn boundary_loops(m: &PolyMesh) -> Vec<Vec<u32>> {
    // Directed boundary half-edges: a face edge (a→b) whose reverse (b→a) no face has.
    let mut directed: HashSet<(u32, u32)> = HashSet::new();
    for f in &m.faces {
        for k in 0..f.len() {
            directed.insert((f[k], f[(k + 1) % f.len()]));
        }
    }
    // The hole runs opposite to the faces: from b to a.
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in &directed {
        if !directed.contains(&(b, a)) {
            next.entry(b).or_default().push(a);
        }
    }
    let mut loops = Vec::new();
    let mut used: HashSet<(u32, u32)> = HashSet::new();
    let starts: Vec<u32> = next.keys().copied().collect();
    for s in starts {
        loop {
            let Some(first) = next.get(&s).and_then(|v| v.iter().copied().find(|t| !used.contains(&(s, *t)))) else { break };
            let mut lp = vec![s];
            used.insert((s, first));
            let mut cur = first;
            let mut guard = 0;
            while cur != s && guard < 100_000 {
                lp.push(cur);
                let Some(nx) = next.get(&cur).and_then(|v| v.iter().copied().find(|t| !used.contains(&(cur, *t)))) else { break };
                used.insert((cur, nx));
                cur = nx;
                guard += 1;
            }
            if cur == s && lp.len() >= 3 {
                loops.push(lp);
            }
        }
    }
    loops
}

/// Close holes of up to `max_len` edges: 3 → a triangle, 4 → a quad, otherwise a fan around the
/// centroid. Returns the number of holes closed.
pub fn fill_holes(m: &mut PolyMesh, max_len: usize) -> usize {
    let mut n = 0;
    let simple: Vec<Vec<u32>> = boundary_loops(m).into_iter().flat_map(split_at_repeats).collect();
    for lp in simple {
        if lp.len() > max_len {
            continue;
        }
        match lp.len() {
            3 | 4 => m.faces.push(lp.clone()),
            k => {
                let c = scale(lp.iter().fold([0.0; 3], |s, &i| add(s, m.positions[i as usize])), 1.0 / k as f32);
                m.positions.push(c);
                let ci = (m.positions.len() - 1) as u32;
                for j in 0..k {
                    m.faces.push(vec![lp[j], lp[(j + 1) % k], ci]);
                }
            }
        }
        n += 1;
    }
    n
}

/// Close holes of up to `max_len` edges with their minimum-area triangulation: a long crack is zipped shut where
/// [`fill_holes`]' fan would bridge across it. No new vertices. Returns the number of holes closed.
pub fn fill_holes_min_area(m: &mut PolyMesh, max_len: usize) -> usize {
    let mut n = 0;
    let mut nbr: HashMap<u32, HashSet<u32>> = HashMap::new();
    for f in &m.faces {
        for k in 0..f.len() {
            let (a, b) = (f[k], f[(k + 1) % f.len()]);
            nbr.entry(a).or_default().insert(b);
            nbr.entry(b).or_default().insert(a);
        }
    }
    let simple: Vec<Vec<u32>> = boundary_loops(m).into_iter().flat_map(split_at_repeats).collect();
    for lp in simple {
        if lp.len() < 3 || lp.len() > max_len {
            continue;
        }
        let p: Vec<[f64; 3]> = lp.iter().map(|&i| m.positions[i as usize].map(|x| x as f64)).collect();
        let taken = |a: usize, b: usize| nbr.get(&lp[a]).is_some_and(|s| s.contains(&lp[b]));
        for t in crate::lato::min_area_fill(&p, taken) {
            m.faces.push(t.iter().map(|&k| lp[k]).collect());
        }
        n += 1;
    }
    n
}

/// Split a loop that passes through a vertex more than once ("figure 8") into simple loops.
/// A fan over the whole figure 8 would use the pinch vertex's spoke edge four times.
pub fn split_at_repeats(lp: Vec<u32>) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    for v in lp {
        if let Some(pos) = stack.iter().position(|&s| s == v) {
            let sub: Vec<u32> = stack.drain(pos..).collect();
            if sub.len() >= 3 {
                out.push(sub);
            }
        }
        stack.push(v);
    }
    if stack.len() >= 3 {
        out.push(stack);
    }
    out
}

/// Closest-point queries against the high-detail surface.
pub struct Surface {
    mesh: TriMesh,
}

impl Surface {
    pub fn new(positions: &[V3], tris: &[[u32; 3]]) -> anyhow::Result<Self> {
        let verts: Vec<Vector> = positions.iter().map(|p| Vector::new(p[0], p[1], p[2])).collect();
        let mesh = TriMesh::new(verts, tris.to_vec()).map_err(|e| anyhow::anyhow!("building the surface: {e:?}"))?;
        Ok(Self { mesh })
    }

    pub fn closest(&self, p: V3) -> V3 {
        let q = CompositeShapeRef(&self.mesh).project_local_point_and_get_location(Vector::new(p[0], p[1], p[2]), f32::MAX, false);
        match q {
            Some((_, proj, _)) => [proj.point.x, proj.point.y, proj.point.z],
            None => p,
        }
    }

    /// The closest point, the triangle it lies on (its index in the triangles given to [`Surface::new`]) and its
    /// barycentric coordinates there.
    pub fn closest_on(&self, p: V3) -> Option<(V3, u32, [f32; 3])> {
        let (id, proj, loc) =
            CompositeShapeRef(&self.mesh).project_local_point_and_get_location(Vector::new(p[0], p[1], p[2]), f32::MAX, false)?;
        let bary = loc.barycentric_coordinates().unwrap_or([1.0 / 3.0; 3]);
        Some(([proj.point.x, proj.point.y, proj.point.z], id, bary))
    }

    pub fn trimesh(&self) -> &TriMesh {
        &self.mesh
    }
}

/// Tangential Laplacian smoothing, then projection onto `surface`; `rounds` times.
pub fn relax_and_project(m: &mut PolyMesh, surface: &Surface, rounds: usize, strength: f32) {
    use rayon::prelude::*;
    let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); m.positions.len()];
    for f in &m.faces {
        for k in 0..f.len() {
            let (a, b) = (f[k], f[(k + 1) % f.len()]);
            if !nbrs[a as usize].contains(&b) {
                nbrs[a as usize].push(b);
            }
            if !nbrs[b as usize].contains(&a) {
                nbrs[b as usize].push(a);
            }
        }
    }
    let boundary: HashSet<u32> = boundary_loops(m).into_iter().flatten().collect();
    for _ in 0..rounds {
        let normals = m.vertex_normals();
        let pos = m.positions.clone();
        let moved: Vec<V3> = (0..pos.len())
            .into_par_iter()
            .map(|i| {
                let p = pos[i];
                let nb = &nbrs[i];
                let relaxed = if nb.is_empty() || boundary.contains(&(i as u32)) {
                    p
                } else {
                    let avg = scale(nb.iter().fold([0.0; 3], |s, &j| add(s, pos[j as usize])), 1.0 / nb.len() as f32);
                    let d = sub(avg, p);
                    let n = normals[i];
                    let tangential = sub(d, scale(n, dot(d, n)));
                    add(p, scale(tangential, strength))
                };
                surface.closest(relaxed)
            })
            .collect();
        m.positions = moved;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::health;

    fn grid(n: u32) -> PolyMesh {
        let mut m = PolyMesh::default();
        for y in 0..=n {
            for x in 0..=n {
                m.positions.push([x as f32, y as f32, 0.0]);
            }
        }
        for y in 0..n {
            for x in 0..n {
                let i = y * (n + 1) + x;
                m.faces.push(vec![i, i + 1, i + n + 2, i + n + 1]);
            }
        }
        m
    }

    #[test]
    fn removes_spikes_and_fills_the_hole() {
        let mut m = grid(6);
        // A spike: one face stretched to a far vertex.
        m.positions.push([3.0, 3.0, 50.0]);
        let far = (m.positions.len() - 1) as u32;
        m.faces[20][2] = far;
        let r = clean(&mut m, 4.0, 0.05);
        assert_eq!(r.long_edge_faces, 1);
        assert!(r.holes_filled >= 2); // the spike's hole and the grid's own border
        assert!(boundary_loops(&m).is_empty());
        assert!(m.positions.iter().all(|p| p[2] == 0.0));
    }

    #[test]
    fn fills_a_square_hole_with_a_quad() {
        let mut m = grid(3);
        m.faces.remove(4); // the middle quad
        let loops = boundary_loops(&m);
        assert_eq!(loops.len(), 2); // outer border + the hole
        let inner = loops.iter().find(|l| l.len() == 4).unwrap().clone();
        let before = m.faces.len();
        fill_holes(&mut m, 4);
        assert_eq!(m.faces.len(), before + 1);
        assert!(m.faces.last().unwrap().iter().all(|v| inner.contains(v)));
        assert_eq!(health(&m).nonmanifold_edges, 0);
    }

    #[test]
    fn projects_onto_surface() {
        let mut m = grid(4);
        for p in &mut m.positions {
            p[2] = 0.3;
        }
        let plane = grid(4);
        let s = Surface::new(&plane.positions, &plane.triangles()).unwrap();
        relax_and_project(&mut m, &s, 2, 0.5);
        assert!(m.positions.iter().all(|p| p[2].abs() < 1e-5));
    }
}

#[cfg(test)]
mod split_tests {
    use super::split_at_repeats;

    #[test]
    fn splits_figure_eight() {
        let parts = split_at_repeats(vec![1, 2, 3, 1, 4, 5]);
        assert_eq!(parts, vec![vec![1, 2, 3], vec![1, 4, 5]]);
        assert_eq!(split_at_repeats(vec![1, 2, 3, 4]), vec![vec![1, 2, 3, 4]]);
    }
}
