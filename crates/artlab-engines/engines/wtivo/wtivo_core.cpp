// SPDX-License-Identifier: Apache-2.0
// From WTiVo native/core/wtivo_core.cpp (Mstafa-awad/WTiVo-WatertightVoxel @ 7a0ac7c, Apache-2.0, after CelloCut):
// CGAL Delaunay tetrahedra with direct neighbour export, the edge-degree audit and the largest component, as plain
// C++ (no pybind11, no Eigen). This file uses CGAL's 3D triangulation, which is GPL-3.0-or-later.

#include "wtivo.h"

#include <CGAL/Bbox_3.h>
#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Delaunay_triangulation_cell_base_3.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Triangulation_cell_base_with_info_3.h>
#include <CGAL/Triangulation_data_structure_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>
#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace wtivo {

void tetrahedralize(const std::vector<double>& pts, int threads, std::vector<int32_t>& tets, std::vector<int32_t>& nbrs) {
    using K = CGAL::Exact_predicates_inexact_constructions_kernel;
    using Vb = CGAL::Triangulation_vertex_base_with_info_3<unsigned int, K>;
    using Cb0 = CGAL::Delaunay_triangulation_cell_base_3<K>;
    using Cb = CGAL::Triangulation_cell_base_with_info_3<unsigned int, K, Cb0>;
    using Tds = CGAL::Triangulation_data_structure_3<Vb, Cb, CGAL::Parallel_tag>;
    using DT = CGAL::Delaunay_triangulation_3<K, Tds>;
    using Point = DT::Point;

    const size_t n = pts.size() / 3;
    tets.clear();
    nbrs.clear();
    if (n < 4) throw std::runtime_error("tetrahedralize: fewer than four points");
    tbb::global_control ctl(tbb::global_control::max_allowed_parallelism, (size_t)std::max(1, threads));

    std::vector<std::pair<Point, unsigned int>> points(n);
    double mn[3] = {pts[0], pts[1], pts[2]}, mx[3] = {pts[0], pts[1], pts[2]};
    for (size_t i = 0; i < n; ++i) {
        points[i] = {Point(pts[3*i], pts[3*i+1], pts[3*i+2]), (unsigned int)i};
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], pts[3*i+k]);
            mx[k] = std::max(mx[k], pts[3*i+k]);
        }
    }
    const double pad = 1e-9 + 1e-9 * std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]});
    DT::Lock_data_structure locking_ds(CGAL::Bbox_3(mn[0] - pad, mn[1] - pad, mn[2] - pad, mx[0] + pad, mx[1] + pad, mx[2] + pad), 50);
    DT dt(points.begin(), points.end(), &locking_ds);

    const size_t nt = dt.number_of_finite_cells();
    std::vector<DT::Cell_handle> cells;
    cells.reserve(nt);
    unsigned int ci = 0;
    for (auto c = dt.finite_cells_begin(); c != dt.finite_cells_end(); ++c) {
        c->info() = ci++;
        cells.push_back(c);
    }
    tets.resize(nt * 4);
    nbrs.resize(nt * 4);
    // CelloCut's face slots are 012, 013, 023, 123; CGAL's neighbor(k) is opposite vertex k, so slot fi ↔ 3 − fi.
    static constexpr int neighbor_lut[4] = {3, 2, 1, 0};
    tbb::parallel_for(tbb::blocked_range<size_t>(0, nt, 32768), [&](const auto& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            const auto c = cells[i];
            for (int k = 0; k < 4; ++k) tets[4*i + k] = (int32_t)c->vertex(k)->info();
            for (int fi = 0; fi < 4; ++fi) {
                const auto nb = c->neighbor(neighbor_lut[fi]);
                nbrs[4*i + fi] = dt.is_infinite(nb) ? -1 : (int32_t)nb->info();
            }
        }
    });
}

static inline uint64_t edge_key(uint32_t a, uint32_t b) {
    return a < b ? ((uint64_t)a << 32) | b : ((uint64_t)b << 32) | a;
}

size_t bad_edges(const std::vector<int32_t>& f) {
    std::vector<uint64_t> e(f.size());
    for (size_t i = 0; i < f.size() / 3; ++i)
        for (int k = 0; k < 3; ++k) e[3*i + k] = edge_key((uint32_t)f[3*i + k], (uint32_t)f[3*i + (k + 1) % 3]);
    tbb::parallel_sort(e.begin(), e.end());
    size_t bad = 0;
    for (size_t p = 0; p < e.size();) {
        size_t q = p + 1;
        while (q < e.size() && e[q] == e[p]) ++q;
        if (q - p != 2) ++bad;
        p = q;
    }
    return bad;
}

Mesh largest_component(const Mesh& m, size_t* components) {
    const size_t NF = m.F();
    struct Edge { uint64_t key; uint32_t face; };
    std::vector<Edge> e(NF * 3);
    for (size_t i = 0; i < NF; ++i)
        for (int k = 0; k < 3; ++k) e[3*i + k] = {edge_key((uint32_t)m.f[3*i + k], (uint32_t)m.f[3*i + (k + 1) % 3]), (uint32_t)i};
    tbb::parallel_sort(e.begin(), e.end(), [](const Edge& a, const Edge& b) { return a.key < b.key || (a.key == b.key && a.face < b.face); });
    std::vector<uint32_t> p(NF);
    std::iota(p.begin(), p.end(), 0u);
    auto find = [&](uint32_t x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; };
    for (size_t a = 0; a < e.size();) {
        size_t b = a + 1;
        while (b < e.size() && e[b].key == e[a].key) ++b;
        for (size_t k = a + 1; k < b; ++k) {
            const uint32_t x = find(e[a].face), y = find(e[k].face);
            if (x != y) p[std::max(x, y)] = std::min(x, y);
        }
        a = b;
    }
    struct Box { double mn[3], mx[3]; };
    std::unordered_map<uint32_t, Box> boxes;
    std::vector<uint32_t> root(NF);
    for (size_t i = 0; i < NF; ++i) {
        root[i] = find((uint32_t)i);
        auto it = boxes.find(root[i]);
        if (it == boxes.end()) {
            Box b;
            for (int d = 0; d < 3; ++d) { b.mn[d] = std::numeric_limits<double>::infinity(); b.mx[d] = -b.mn[d]; }
            it = boxes.emplace(root[i], b).first;
        }
        for (int q = 0; q < 3; ++q)
            for (int d = 0; d < 3; ++d) {
                const double x = m.v[3*(size_t)m.f[3*i + q] + d];
                it->second.mn[d] = std::min(it->second.mn[d], x);
                it->second.mx[d] = std::max(it->second.mx[d], x);
            }
    }
    if (components) *components = boxes.size();
    uint32_t best = 0;
    double ext = -1;
    for (const auto& [r, b] : boxes) {
        const double x = std::max({b.mx[0] - b.mn[0], b.mx[1] - b.mn[1], b.mx[2] - b.mn[2]});
        if (x > ext || (x == ext && r < best)) { ext = x; best = r; }
    }
    Mesh out;
    std::vector<int32_t> remap(m.V(), -1);
    for (size_t i = 0; i < NF; ++i) {
        if (root[i] != best) continue;
        for (int q = 0; q < 3; ++q) {
            int32_t& r = remap[(size_t)m.f[3*i + q]];
            if (r < 0) {
                r = (int32_t)out.V();
                for (int d = 0; d < 3; ++d) out.v.push_back(m.v[3*(size_t)m.f[3*i + q] + d]);
            }
            out.f.push_back(r);
        }
    }
    return out;
}

}  // namespace wtivo
