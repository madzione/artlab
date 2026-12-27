// SPDX-License-Identifier: Apache-2.0
// wtivo.cpp — artlab's Linux port of WTiVo (Mstafa-awad/WTiVo-WatertightVoxel @ 7a0ac7c): a watertight remesh after
// Pixal3D (docs/watertight.md). Pipeline: thick unsigned field (OpenVDB) → FaithC/QEF anchor points → Delaunay tetrahedra (CGAL)
// → CelloCut graph cut (max-flow on the CPU) → cut surface → signed field → FaithC contour. No Python, no CUDA.
//
// Source files are Apache-2.0 (the WTiVo parts keep their notices); the engine links CGAL's GPL triangulation, so the
// program as a whole is GPL-3.0-or-later. It runs as its own process; artlab (Apache-2.0) never links it.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wtivo {

struct Mesh {
    std::vector<float> v;    // xyz per vertex
    std::vector<int32_t> f;  // three indices per triangle
    size_t V() const { return v.size() / 3; }
    size_t F() const { return f.size() / 3; }
};

struct FaithcOptions {
    std::string tri_mode = "auto";
    bool clamp_anchors = true;
    double lambda_n = 1.0, lambda_d = 0.1;
};

struct FaithcStats {
    double encode_s = 0, decode_s = 0;
    size_t active_cells = 0, topology_vertices = 0, quads = 0, split_cells = 0;
    size_t bad_before = 0, fan_duplicates = 0, bad_after_split = 0, loops_capped = 0, bad_final = 0;
};

struct BudgetStats {
    size_t candidates = 0, selected = 0, strong_before = 0, strong_after = 0;
    double encode_s = 0, select_s = 0;
};

// A sparse OpenVDB distance field around a triangle mesh (WTiVo's SparseUDF without pybind11).
class SparseUDF {
public:
    // `signed_level_set`: meshToLevelSet (inside negative) instead of meshToUnsignedDistanceField.
    SparseUDF(const std::vector<float>& points, const std::vector<int32_t>& tris, double voxel_size,
              float band_voxels, int threads, bool signed_level_set);
    ~SparseUDF();

    // FaithC contour of the field's `iso` level set, with WTiVo's edge-manifold finalisation.
    Mesh faithc_mesh(double iso, const FaithcOptions& o, int threads, FaithcStats& st) const;
    // FaithC/QEF anchors at `iso`, the best `target` by spatial hash + feature weight (xyz per point).
    std::vector<double> point_budget(double iso, size_t target, const FaithcOptions& o, double feature_weight,
                                     int threads, BudgetStats& st) const;
    // 0 where the field at a tetrahedron's centroid is ≤ threshold (the thickened input shell), else 1.
    std::vector<uint8_t> tet_labels(const std::vector<double>& verts, const std::vector<int32_t>& tets,
                                    double threshold, int threads) const;
    // The field at each point (xyz floats), trilinear; the background beyond the band.
    std::vector<float> sample(const std::vector<float>& pts, int threads) const;

    double build_seconds() const;
    size_t active_voxels() const;
    size_t memory_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// CGAL Delaunay tetrahedra of `points` (xyz doubles): four vertex indices per tet, and four neighbours per tet in
// CelloCut's face-slot order (slot k = face {0,1,2},{0,1,3},{0,2,3},{1,2,3}; −1 = the infinite cell).
void tetrahedralize(const std::vector<double>& points, int threads, std::vector<int32_t>& tets,
                    std::vector<int32_t>& nbrs);

struct CutStats {
    size_t free_nodes = 0, fixed_source = 0, fixed_sink = 0, free_edges = 0;
    int64_t flow = 0;
    double build_s = 0, solve_s = 0;
    std::string solver;
};

// CelloCut's graph cut over the tetrahedra (WTiVo's reduced graph). `labels` in: 0 = shell; out: 0 = inside.
// Face capacity = area · cap_scale, times (1 + fill) when both tets share a label.
void graph_cut(const std::vector<double>& verts, const std::vector<int32_t>& tets, const std::vector<int32_t>& nbrs,
               std::vector<uint8_t>& labels, double fill, double cap_scale, int threads, const std::string& solver,
               CutStats& st);

// The faces between inside (label 0) tets and the rest, wound outward; unused vertices dropped.
Mesh cut_surface(const std::vector<double>& verts, const std::vector<int32_t>& tets, const std::vector<int32_t>& nbrs,
                 const std::vector<uint8_t>& labels);

// Undirected edges not used by exactly two faces (WTiVo's is_watertight).
size_t bad_edges(const std::vector<int32_t>& faces);

// The shared-edge component with the largest bounding-box extent (WTiVo's largest_component).
Mesh largest_component(const Mesh& m, size_t* components);

}  // namespace wtivo
