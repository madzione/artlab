//! UV unwrapping with xatlas (MIT, © Jonathan Young; vendored in `vendor/`).
//! Polygons are accepted as input so charts follow the quad layout; the output is triangles.

use std::os::raw::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CO {
    resolution: u32,
    padding: u32,
    max_cost: f32,
    max_iterations: u32,
    normal_deviation_weight: f32,
    straightness_weight: f32,
    brute_force: u32,
}

#[repr(C)]
struct CR {
    atlas: *mut c_void,
    vertex_count: u32,
    index_count: u32,
    chart_count: u32,
    width: u32,
    height: u32,
    utilization: f32,
    error: i32,
    packs: u32,
    first_width: u32,
    first_height: u32,
}

unsafe extern "C" {
    fn artlab_xatlas_unwrap(
        positions: *const f32,
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
        face_sizes: *const u8,
        face_count: u32,
        face_groups: *const u32,
        opts: CO,
    ) -> CR;
    fn artlab_xatlas_read(atlas: *mut c_void, xref: *mut u32, uv: *mut f32, indices: *mut u32);
    fn artlab_xatlas_free(atlas: *mut c_void);
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Atlas size in texels; charts are packed to fit it (re-packed smaller when xatlas' own atlas is larger).
    pub resolution: u32,
    /// Texels between charts (the bake dilates into them).
    pub padding: u32,
    /// Chart growth limit. xatlas' default is 2.0; higher gives fewer, larger charts (more stretch).
    pub max_cost: f32,
    pub max_iterations: u32,
    pub normal_deviation_weight: f32,
    pub straightness_weight: f32,
    pub brute_force: bool,
}

impl Unwrapped {
    /// Fan-triangulated faces.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.faces.iter().flat_map(|f| (1..f.len() - 1).map(move |i| [f[0], f[i], f[i + 1]])).collect()
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            resolution: 2048,
            padding: 4,
            max_cost: 2.0,
            max_iterations: 2,
            normal_deviation_weight: 2.0,
            straightness_weight: 6.0,
            brute_force: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Unwrapped {
    /// For every output vertex, the input vertex it came from (seams duplicate vertices).
    pub xref: Vec<u32>,
    /// Normalised UVs (0..1), one per output vertex.
    pub uv: Vec<[f32; 2]>,
    /// Output faces (same polygons as the input, in order), indexing output vertices.
    pub faces: Vec<Vec<u32>>,
    pub charts: u32,
    pub width: u32,
    pub height: u32,
    /// Share of the atlas covered by charts.
    pub utilization: f32,
    /// Packing passes: more than 1 when xatlas' own atlas came out larger than the resolution and the charts were
    /// packed again at a smaller scale (docs/model-and-refine.md#unwrapping-large-meshes).
    pub packs: u32,
    /// The size of xatlas' first atlas, before any re-pack.
    pub first_size: (u32, u32),
    /// Faces xatlas ignored (degenerate); their corners reuse UVs of the same vertex elsewhere.
    pub ignored_faces: usize,
}

/// Unwrap a polygon mesh. `faces` are vertex index lists (3 or more each).
///
/// Polygons are fan-triangulated here and xatlas gets plain indexed triangles: its polygon path
/// (`faceVertexCount`) proved unreliable (wrong index mapping, crashes). A smooth quad diagonal
/// costs nothing to keep inside a chart, so quads stay together and are rebuilt in `faces`.
pub fn unwrap(positions: &[[f32; 3]], faces: &[Vec<u32>], opts: Options) -> Result<Unwrapped, String> {
    unwrap_grouped(positions, faces, None, opts)
}

struct AtlasGuard(*mut c_void);

impl Drop for AtlasGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `artlab_xatlas_unwrap` and is freed exactly once.
            unsafe { artlab_xatlas_free(self.0) };
        }
    }
}

/// Like [`unwrap`], with a group id per input face: charts never cross groups, and xatlas charts the groups in
/// parallel (one connected mesh is otherwise charted on one thread: 4–5 min for 400k faces, docs/model-and-refine.md#hi3d).
pub fn unwrap_grouped(positions: &[[f32; 3]], faces: &[Vec<u32>], groups: Option<&[u32]>, opts: Options) -> Result<Unwrapped, String> {
    if positions.is_empty() || faces.is_empty() {
        return Err("empty mesh".into());
    }
    if positions.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
        return Err("mesh contains non-finite vertex positions".into());
    }
    if let Some(g) = groups
        && g.len() != faces.len()
    {
        return Err(format!("{} groups for {} faces", g.len(), faces.len()));
    }
    let vertex_count = u32::try_from(positions.len()).map_err(|_| "too many vertices for xatlas".to_string())?;
    let mut indices: Vec<u32> = Vec::with_capacity(faces.len().saturating_mul(6));
    let mut tri_face: Vec<u32> = Vec::with_capacity(faces.len().saturating_mul(2));
    for (fi, f) in faces.iter().enumerate() {
        if f.len() < 3 {
            return Err(format!("face with {} vertices", f.len()));
        }
        if f.iter().any(|&i| i as usize >= positions.len()) {
            return Err("face index out of range".into());
        }
        let fi = u32::try_from(fi).map_err(|_| "too many faces for xatlas".to_string())?;
        for i in 1..f.len() - 1 {
            indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
            tri_face.push(fi);
        }
    }
    let index_count = u32::try_from(indices.len()).map_err(|_| "too many indices for xatlas".to_string())?;
    let face_count = u32::try_from(indices.len() / 3).map_err(|_| "too many triangles for xatlas".to_string())?;
    if index_count == 0 || face_count == 0 {
        return Err("empty mesh".into());
    }
    let tri_groups: Option<Vec<u32>> = groups.map(|g| tri_face.iter().map(|&f| g[f as usize]).collect());
    let co = CO {
        resolution: opts.resolution,
        padding: opts.padding,
        max_cost: opts.max_cost,
        max_iterations: opts.max_iterations,
        normal_deviation_weight: opts.normal_deviation_weight,
        straightness_weight: opts.straightness_weight,
        brute_force: opts.brute_force as u32,
    };
    // xatlas drops every face whose area is at most FLT_EPSILON (1.2e-7) in absolute units, and gives its corners
    // UV (0, 0): on a refined 1 M-face character about 2 units tall that was 10 % of the triangles, painted with
    // whatever colour texel (0, 0) holds (docs/model-and-refine.md#unwrapping-large-meshes). Charts and packing don't depend on the scale,
    // so the mesh is handed over centred and scaled to SIZE units across.
    const SIZE: f32 = 1000.0;
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
    let scale = if extent.is_finite() && extent > 0.0 { SIZE / extent } else { 1.0 };
    let centre: [f32; 3] = std::array::from_fn(|k| if lo[k].is_finite() { 0.5 * (lo[k] + hi[k]) } else { 0.0 });
    let scaled: Vec<[f32; 3]> = positions.iter().map(|p| std::array::from_fn(|k| (p[k] - centre[k]) * scale)).collect();
    let group_ptr = tri_groups.as_ref().filter(|g| !g.is_empty()).map_or(std::ptr::null(), |g| g.as_ptr());
    // SAFETY: all pointers are non-null and valid for the non-zero lengths passed; xatlas copies the input.
    let r = unsafe {
        artlab_xatlas_unwrap(
            scaled.as_ptr() as *const f32,
            vertex_count,
            indices.as_ptr(),
            index_count,
            std::ptr::null(),
            face_count,
            group_ptr,
            co,
        )
    };
    let atlas = AtlasGuard(r.atlas);
    if r.error != 0 || atlas.0.is_null() {
        return Err(format!("xatlas refused the mesh (error {})", r.error));
    }
    let mut xref = vec![0u32; r.vertex_count as usize];
    let mut uvf = vec![0f32; (r.vertex_count as usize).checked_mul(2).ok_or("xatlas vertex count overflow")?];
    let mut idx = vec![0u32; r.index_count as usize];
    // SAFETY: buffers are sized from the counts xatlas reported; `atlas` frees `r.atlas` on drop.
    unsafe {
        artlab_xatlas_read(
            atlas.0,
            if xref.is_empty() { std::ptr::null_mut() } else { xref.as_mut_ptr() },
            if uvf.is_empty() { std::ptr::null_mut() } else { uvf.as_mut_ptr() },
            if idx.is_empty() { std::ptr::null_mut() } else { idx.as_mut_ptr() },
        );
    }
    drop(atlas);
    if idx.len() != indices.len() || xref.iter().any(|&x| x as usize >= positions.len()) {
        return Err("xatlas returned an inconsistent mesh".into());
    }
    let mut uv: Vec<[f32; 2]> = uvf.as_chunks::<2>().0.to_vec();
    // Ignored (degenerate) triangles keep unset indices: point them at an output vertex of the
    // same input vertex, or a new one at uv (0, 0).
    let mut first_out: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (o, &v) in xref.iter().enumerate() {
        first_out.entry(v).or_insert(o as u32);
    }
    let n_out = xref.len() as u32;
    let mut ignored = 0;
    for (k, out) in idx.iter_mut().enumerate() {
        if *out >= n_out {
            if k % 3 == 0 {
                ignored += 1;
            }
            let v = indices[k];
            *out = match first_out.get(&v) {
                Some(&o) => o,
                None => {
                    xref.push(v);
                    uv.push([0.0, 0.0]);
                    let o = (xref.len() - 1) as u32;
                    first_out.insert(v, o);
                    o
                }
            };
        }
    }
    let triangles: Vec<[u32; 3]> = idx.as_chunks::<3>().0.to_vec();
    // Rebuild each polygon from its fan when its triangles agree on the shared corners.
    let mut out_faces = Vec::with_capacity(faces.len());
    let mut t = 0usize;
    for f in faces {
        let n = f.len() - 2;
        let tris = &triangles[t..t + n];
        let joined = tris.windows(2).all(|w| w[0][0] == w[1][0] && w[0][2] == w[1][1]);
        if joined {
            let mut poly = vec![tris[0][0], tris[0][1]];
            poly.extend(tris.iter().map(|tr| tr[2]));
            out_faces.push(poly);
        } else {
            out_faces.extend(tris.iter().map(|tr| tr.to_vec()));
        }
        t += n;
    }
    Ok(Unwrapped {
        xref,
        uv,
        faces: out_faces,
        charts: r.chart_count,
        width: r.width,
        height: r.height,
        utilization: r.utilization,
        packs: r.packs,
        first_size: (r.first_width, r.first_height),
        ignored_faces: ignored,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_triangles_get_real_uvs() {
        // a 40×40 grid 0.0004 units across: every triangle's area (2e-10) is far below xatlas' FLT_EPSILON
        let n = 40u32;
        let d = 1e-5f32;
        let p: Vec<[f32; 3]> = (0..=n).flat_map(|j| (0..=n).map(move |i| [i as f32 * d, j as f32 * d, 0.0])).collect();
        let f: Vec<Vec<u32>> = (0..n)
            .flat_map(|j| (0..n).map(move |i| vec![j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i]))
            .collect();
        let u = unwrap(&p, &f, Options { resolution: 256, ..Default::default() }).unwrap();
        let tris = u.triangles();
        let flat = tris.iter().filter(|t| t.iter().all(|&v| u.uv[v as usize] == u.uv[t[0] as usize])).count();
        assert_eq!(flat, 0, "{flat} of {} triangles have all corners on one UV", tris.len());
    }

    #[test]
    fn many_small_charts_still_fit_the_resolution() {
        // 3000 separate triangles: each its own chart, so the padding around them is most of the atlas and xatlas'
        // own estimate overflows the resolution (docs/model-and-refine.md#unwrapping-large-meshes). With padding 2 they can fit (each
        // chart needs about (1 + 2·2 + 1)² texels); with padding 4 at 512 they couldn't at any scale.
        let mut p = vec![];
        let mut f = vec![];
        for i in 0..3000u32 {
            let (x, y) = ((i % 60) as f32 * 2.0, (i / 60) as f32 * 2.0);
            let z = (i % 7) as f32 * 0.3;
            let b = p.len() as u32;
            p.extend([[x, y, z], [x + 1.0, y, z + 0.2], [x, y + 1.0, z - 0.1]]);
            f.push(vec![b, b + 1, b + 2]);
        }
        let u = unwrap(&p, &f, Options { resolution: 512, padding: 2, ..Default::default() }).unwrap();
        assert!(u.first_size.0 > 512 || u.first_size.1 > 512, "first atlas {:?} already fits: the test needs an overflow", u.first_size);
        assert!(u.packs > 1);
        assert!(u.width <= 512 && u.height <= 512, "atlas {}x{} after {} packs", u.width, u.height, u.packs);
        assert!(u.uv.iter().all(|t| (0.0..=1.0).contains(&t[0]) && (0.0..=1.0).contains(&t[1])));
    }

    #[test]
    fn unwraps_a_cube_of_quads() {
        let p = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
        let f: Vec<Vec<u32>> =
            vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]];
        let u = unwrap(&p, &f, Options { resolution: 256, ..Default::default() }).unwrap();
        assert_eq!(u.faces.len(), 6);
        assert!(u.faces.iter().all(|f| f.len() == 4));
        assert!(u.charts >= 1 && u.charts <= 6);
        assert!(u.uv.iter().all(|t| (0.0..=1.0).contains(&t[0]) && (0.0..=1.0).contains(&t[1])));
        assert!(u.xref.iter().all(|&x| x < 8));
        // Every output face maps back onto input vertices of one input face.
        for out in &u.faces {
            let back: Vec<u32> = out.iter().map(|&v| u.xref[v as usize]).collect();
            assert!(f.iter().any(|inp| back.iter().all(|b| inp.contains(b))), "{back:?}");
        }
    }

    #[test]
    fn mixed_quads_and_triangles() {
        let p = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [2., 0., 0.]];
        let f: Vec<Vec<u32>> = vec![vec![0, 1, 2, 3], vec![1, 4, 2]];
        let u = unwrap(&p, &f, Options { resolution: 128, ..Default::default() }).unwrap();
        // A flat quad stays one quad (its diagonal is inside one chart).
        assert_eq!(u.faces.iter().map(|x| x.len()).collect::<Vec<_>>(), vec![4, 3]);
        for (out, inp) in u.faces.iter().zip(&f) {
            let back: Vec<u32> = out.iter().map(|&v| u.xref[v as usize]).collect();
            assert_eq!(&back, inp);
        }
    }

    #[test]
    fn rejects_empty_and_non_finite_meshes() {
        let p = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        assert!(unwrap_grouped(&p, &[], Some(&[]), Options::default()).is_err());
        assert!(unwrap(&[], &[vec![0, 1, 2]], Options::default()).is_err());
        let bad = [[f32::NAN, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        assert!(unwrap(&bad, &[vec![0, 1, 2]], Options::default()).is_err());
    }
}
