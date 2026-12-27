// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): meshes. Marching cubes with cases generated here (not a copied table), FQMS
// simplification, health counts, OBJ. Copyright 2026 the artlab authors, Apache-2.0.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace d3v3 {

struct Mesh {
    std::vector<float> v;   // 3 * V
    std::vector<int> f;     // 3 * F
    size_t nv() const { return v.size() / 3; }
    size_t nf() const { return f.size() / 3; }
};

// Marching cubes. Corner k of a cell sits at (k & 1, k >> 1 & 1, k >> 2 & 1). For each of the 256 sign cases the
// surface is traced face by face around the cell: on each face, every run of inside corners is cut off by one segment
// (so on an ambiguous face the inside corners stay apart, the same choice in both cells that share the face, so the
// surface has no cracks), and the segments chain into loops. A loop of three is a triangle; a quad is split along a
// diagonal whose ends share no cell face; anything else is fanned around an added vertex at the loop's centre (id
// 12 + loop). No inner edge then lies on a cell face, so neighbouring cells never create the same edge twice.
// Inside is `value < 0`; triangles face from inside to outside.
struct McCases {
    std::array<std::pair<int, int>, 12> edge;       // corner pairs, low corner first
    std::vector<std::array<int, 3>> tris[256];      // vertex ids per triangle: edges 0..11, loop centres 12 + loop
    std::vector<std::vector<int>> loops[256];       // edge ids per loop
};
const McCases& mc_cases();

// Dense grid nx·ny·nz, value index (x·ny + y)·nz + z. Vertices in grid units (x, y, z).
Mesh marching_cubes_dense(const float* vol, int nx, int ny, int nz);

// Sparse samples: sorted keys (x·R + y)·R + z on an R³ lattice and their values. A cell is meshed only when all
// eight of its corners are samples (Direct3D-V3's sparse_mc rule). Vertices in grid units.
Mesh marching_cubes_sparse(const std::vector<int64_t>& keys, const std::vector<float>& val, int64_t R);

// Direct3D-V3's hole filling (fill_holes.py + fillhole kernels): faces with two open edges and the first face on
// each non-manifold edge are dropped, the open edges are chained into loops (upstream's walk, quirks kept) and every
// loop whose edges, and every ear's closing edge, are at most `max_edge` long is ear-clipped (smallest turning angle
// about the loop's normal first, an ear that would duplicate an existing edge last). Returns the faces added.
size_t fill_holes(Mesh& m, double max_edge);

// Direct3D-V3's mesh_patches: centre the mesh, scale its longest side to 1.9, halve it into [-0.5, 0.5]; every
// voxel (pitch 1/(res-1)) a triangle touches is set; voxel p marks the patches of p/patch and min(p+1, res-1)/patch
// on each axis; while there are more than `max_tokens` patches, shrink by 0.99. Patches sorted (x, y, z).
std::vector<std::array<int, 3>> mesh_patches(const Mesh& m, int res, int patch, size_t max_tokens, float* scale_out = nullptr);

// Direct3D-V3's sparse_mc_infer without the hole filling: the patch SDFs (voxel (dx·P + dy)·P + dz of each patch, minus
// `threshold`) on the res³ lattice, samples at res−1 dropped, marching cubes, vertices index / (res − 1) − 0.5.
Mesh sparse_sdf_mesh(const std::vector<float>& sdf, const std::vector<std::array<int, 3>>& coords, int res, int patch,
                     float threshold);

// Fast Quadric Mesh Simplification (aggressiveness 5, borders free) to `target` faces when above it.
Mesh simplify(const Mesh& m, int target);
// Drop connected parts (over shared edges) under `ratio` of the faces; the largest always stays. Upstream keeps every
// part; artlab's Refine detail drops debris below 0.5 % as its Hi3D port does (docs/model-and-refine.md#refine-detail).
Mesh drop_small_parts(const Mesh& m, double ratio);
// Merge vertices closer than `eps` (grid quantised), drop degenerate faces.
Mesh weld(const Mesh& m, float eps);
// Signed volume (positive when faces point outwards on a closed mesh).
double signed_volume(const Mesh& m);

// Health numbers: open (boundary) edges, edges with more than two faces, connected face components.
struct Health { size_t open = 0, nonmanifold = 0, components = 0; };
Health health(const Mesh& m);

Mesh read_obj(const std::string& path);
void write_obj(const Mesh& m, const std::string& path);

} // namespace d3v3
