// hi3d.cpp — mesh side of Hi3D (sparc3d/sparcubes, ops/voxelize.py, ops/flexicubes, docs/model-and-refine.md#hi3d): FlexiCubes extraction
// from the decoded corners, ear-clip hole fill, the adaptive surface voxeliser between passes, and the final clean-up.
// Apache-2.0; ports Hi3D (Hi3D Open License 1.0), FlexiCubes (NVIDIA, Apache-2.0) and pytorch-voxelization's test.
#pragma once
#include <array>
#include <string>
#include <vector>

namespace hi3d {

struct Decoded;

struct Mesh {
    std::vector<float> v;   // 3 * V
    std::vector<int> f;     // 3 * F
    size_t nv() const { return v.size() / 3; }
    size_t nf() const { return f.size() / 3; }
};

// point_to_mesh: corner attributes averaged onto shared cube vertices, sign from the logits, FlexiCubes (no learnt
// weights) over the voxels. Positions in decoded grid units.
Mesh extract(const Decoded& d);

// fill_mesh_holes: every boundary loop of 3..max_loop vertices closed by ear clipping.
void fill_holes(Mesh& m, int max_loop = 10000);

// adaptive_vox: surface voxels of `m` on a `res` grid (3-voxel margin), the grid shrunk by 0.95 until at most
// `budget` voxels remain. `used` receives the grid actually used.
std::vector<std::array<int, 3>> adaptive_voxelize(const Mesh& m, int res, int budget, int* used = nullptr);

// postprocess_mesh: drop components under `ratio` of the faces (the largest always stays), simplify to `target`
// faces (Fast Quadric Mesh Simplification, aggressiveness 5), centre on the vertex mean and scale to radius 1.
Mesh postprocess(const Mesh& m, int target, double ratio = 0.005);
// The two halves of postprocess: the component filter, and simplify + centre + radius 1.
Mesh drop_small_components(const Mesh& m, double ratio);
Mesh simplify_normalise(const Mesh& m, int target);

// Health numbers for checks: open (boundary) edges, edges with more than two faces, connected face components.
struct Health { size_t open = 0, nonmanifold = 0, components = 0; };
Health health(const Mesh& m);

// Wavefront OBJ (v / f lines; polygons fanned; texture and normal indices ignored).
Mesh read_obj(const std::string& path);
void write_obj(const Mesh& m, const std::string& path);

} // namespace hi3d
