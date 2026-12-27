// SPDX-License-Identifier: Apache-2.0
// From WTiVo native/vdb/wtivo_vdb.cpp (Mstafa-awad/WTiVo-WatertightVoxel @ 7a0ac7c), lines 1-1004 kept as they are
// apart from the pybind11 includes; the SparseUDF class below is artlab's plain C++ version of the pybind one (docs/watertight.md).
// Modified for WTiVo in 2026; changes are described in NOTICE.
//
// WTiVo sparse OpenVDB + Faithful Contouring bridge.
//
// This file preserves the tested WTiVo v6.21/v6.33.1 implementation. It is
// based on the Apache-2.0 CelloCut pipeline and implements FaithC-inspired
// FCT/QEF contour extraction/manifold repair behavior. FaithC itself is
// Apache-2.0. OpenVDB 12+ is Apache-2.0.
// See NOTICE and THIRD_PARTY_NOTICES.md for attribution.

#include <openvdb/openvdb.h>
#include <openvdb/tools/MeshToVolume.h>
#include <openvdb/tools/VolumeToMesh.h>
#include <openvdb/tools/Interpolation.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>
#include <tbb/global_control.h>
#include <tbb/enumerable_thread_specific.h>
#include <chrono>
#include <vector>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <memory>
#include <algorithm>
#include <cmath>
#include <string>
#include <limits>
#include <iterator>
#include <unordered_map>
#include <unordered_set>

using Clock = std::chrono::steady_clock;

namespace {

struct FCTToken {
    openvdb::Coord coord;
    openvdb::Vec3f anchor;
    openvdb::Vec3f normal;
    // Local geometric importance used only by the point-budget proxy path.
    // 0 ~= locally planar; 1 ~= strong normal/QEF disagreement.
    float feature = 0.0f;
    // FaithC decoder only needs one authoritative copy of each global edge.
    // These are local CubeGrid edges 0 (+X), 4 (+Y), 8 (+Z).
    std::int8_t flux_x = 0;
    std::int8_t flux_y = 0;
    std::int8_t flux_z = 0;

    // v6.18 manifold topology:
    // A single scalar-field cell may contain more than one disconnected
    // surface sheet. edge_mask records the local cube edges belonging to this
    // sheet. component_count is identical for all subtokens of the cell.
    std::uint16_t edge_mask = 0;
    std::uint8_t component_count = 1;
};

struct Tri3i {
    std::int32_t a, b, c;
};

struct BudgetCandidate {
    openvdb::Vec3f anchor;
    float feature = 0.0f;
    std::uint32_t hash = 0;
};

static inline std::uint32_t budget_coord_hash(const openvdb::Coord& c)
{
    // Deterministic avalanche hash. Coordinate-derived randomness avoids
    // directional striping/checkerboards while remaining perfectly repeatable.
    std::uint32_t h = 0x9e3779b9u;
    auto mix = [&](std::uint32_t v) {
        v ^= v >> 16;
        v *= 0x7feb352du;
        v ^= v >> 15;
        v *= 0x846ca68bu;
        v ^= v >> 16;
        h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::uint32_t>(c.x()));
    mix(static_cast<std::uint32_t>(c.y()));
    mix(static_cast<std::uint32_t>(c.z()));
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

static inline double budget_candidate_score(
    const BudgetCandidate& p, double feature_weight)
{
    constexpr double INV_U32 = 1.0 / 4294967296.0;
    const double spatial_hash = static_cast<double>(p.hash) * INV_U32;
    return spatial_hash + feature_weight * static_cast<double>(p.feature);
}

static inline double sqr(double x) { return x * x; }

static inline openvdb::Vec3d v3(double x, double y, double z) {
    return openvdb::Vec3d(x, y, z);
}

static inline double dot3(const openvdb::Vec3d& a, const openvdb::Vec3d& b) {
    return a.x()*b.x() + a.y()*b.y() + a.z()*b.z();
}

static inline openvdb::Vec3d cross3(const openvdb::Vec3d& a, const openvdb::Vec3d& b) {
    return openvdb::Vec3d(
        a.y()*b.z() - a.z()*b.y(),
        a.z()*b.x() - a.x()*b.z(),
        a.x()*b.y() - a.y()*b.x());
}

static inline double len3(const openvdb::Vec3d& a) {
    return std::sqrt(std::max(0.0, dot3(a, a)));
}

static inline openvdb::Vec3d normalize3(const openvdb::Vec3d& a, const openvdb::Vec3d& fallback = openvdb::Vec3d(1.0,0.0,0.0)) {
    const double l = len3(a);
    if (l <= 1.0e-20 || !std::isfinite(l)) return fallback;
    return a / l;
}

// Small, pivoted 3x3 solve for the regularized FaithC/QEF normal equations.
static bool solve3x3(double A[3][3], double b[3], double x[3]) {
    double M[3][4] = {
        {A[0][0], A[0][1], A[0][2], b[0]},
        {A[1][0], A[1][1], A[1][2], b[1]},
        {A[2][0], A[2][1], A[2][2], b[2]},
    };
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double a = std::abs(M[r][col]);
            if (a > best) { best = a; pivot = r; }
        }
        if (best < 1.0e-12 || !std::isfinite(best)) return false;
        if (pivot != col) for (int c = col; c < 4; ++c) std::swap(M[pivot][c], M[col][c]);
        const double inv = 1.0 / M[col][col];
        for (int c = col; c < 4; ++c) M[col][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    x[0] = M[0][3]; x[1] = M[1][3]; x[2] = M[2][3];
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

// Atom3d/FaithC CubeGrid corner order and edge order.
static constexpr int CORNER_OFF[8][3] = {
    {0,0,0}, {1,0,0}, {0,1,0}, {1,1,0},
    {0,0,1}, {1,0,1}, {0,1,1}, {1,1,1},
};
static constexpr int EDGE_CORNERS[12][2] = {
    {0,1}, {2,3}, {4,5}, {6,7}, // +X
    {0,2}, {1,3}, {4,6}, {5,7}, // +Y
    {0,4}, {1,5}, {2,6}, {3,7}, // +Z
};
static constexpr int EDGE_AXIS[12] = {0,0,0,0, 1,1,1,1, 2,2,2,2};

// Cube faces in cyclic corner order and the matching cyclic boundary edges.
// Ambiguous 4-crossing faces are paired using a deterministic bilinear-center
// decider based ONLY on that face's scalar values, so neighboring cells agree.
static constexpr int FACE_CORNERS[6][4] = {
    {0,1,3,2}, // z=0
    {4,5,7,6}, // z=1
    {0,1,5,4}, // y=0
    {2,3,7,6}, // y=1
    {0,2,6,4}, // x=0
    {1,3,7,5}, // x=1
};
static constexpr int FACE_EDGES[6][4] = {
    {0,5,1,4},
    {2,7,3,6},
    {0,9,2,8},
    {1,11,3,10},
    {4,10,6,8},
    {5,11,7,9},
};

static openvdb::Vec3d trilinear_gradient(const double f[8], double u, double v, double w) {
    const double gx =
        (1-v)*(1-w)*(f[1]-f[0]) + v*(1-w)*(f[3]-f[2]) +
        (1-v)*w*(f[5]-f[4])     + v*w*(f[7]-f[6]);
    const double gy =
        (1-u)*(1-w)*(f[2]-f[0]) + u*(1-w)*(f[3]-f[1]) +
        (1-u)*w*(f[6]-f[4])     + u*w*(f[7]-f[5]);
    const double gz =
        (1-u)*(1-v)*(f[4]-f[0]) + u*(1-v)*(f[5]-f[1]) +
        (1-u)*v*(f[6]-f[2])     + u*v*(f[7]-f[3]);
    return openvdb::Vec3d(gx, gy, gz);
}

static double trilinear_value(const double f[8], double u, double v, double w) {
    const double c00 = f[0]*(1-u) + f[1]*u;
    const double c10 = f[2]*(1-u) + f[3]*u;
    const double c01 = f[4]*(1-u) + f[5]*u;
    const double c11 = f[6]*(1-u) + f[7]*u;
    const double c0 = c00*(1-v) + c10*v;
    const double c1 = c01*(1-v) + c11*v;
    return c0*(1-w) + c1*w;
}

static bool make_fct_token(
    const openvdb::FloatGrid& grid,
    const openvdb::FloatGrid::ConstAccessor& acc,
    const openvdb::Coord& c,
    double isovalue,
    bool clamp_anchor,
    double lambda_n,
    double lambda_d,
    FCTToken& out)
{
    double phi[8];
    bool inside[8];
    int inside_count = 0;
    for (int q = 0; q < 8; ++q) {
        const openvdb::Coord p(c.x()+CORNER_OFF[q][0], c.y()+CORNER_OFF[q][1], c.z()+CORNER_OFF[q][2]);
        phi[q] = static_cast<double>(acc.getValue(p)) - isovalue;
        // Tie zero toward the inside side. This keeps exact zero crossings on
        // grid vertices/edges instead of silently deleting them.
        inside[q] = (phi[q] <= 0.0);
        inside_count += inside[q] ? 1 : 0;
    }
    if (inside_count == 0 || inside_count == 8) return false;

    std::array<openvdb::Vec3d, 12> samples;
    std::array<openvdb::Vec3d, 12> normals;
    std::array<std::int8_t, 12> flux{};
    int ns = 0;

    const double h = grid.voxelSize().x();
    const openvdb::Vec3d cell_world = grid.transform().indexToWorld(openvdb::Vec3d(c.x(), c.y(), c.z()));

    for (int e = 0; e < 12; ++e) {
        const int a = EDGE_CORNERS[e][0], b = EDGE_CORNERS[e][1];
        if (inside[a] == inside[b]) continue;
        const double denom = phi[a] - phi[b];
        double t = (std::abs(denom) > 1.0e-30) ? (phi[a] / denom) : 0.5;
        t = std::min(1.0, std::max(0.0, t));

        double u = static_cast<double>(CORNER_OFF[a][0]);
        double v = static_cast<double>(CORNER_OFF[a][1]);
        double w = static_cast<double>(CORNER_OFF[a][2]);
        if (EDGE_AXIS[e] == 0) u += t;
        else if (EDGE_AXIS[e] == 1) v += t;
        else w += t;

        const openvdb::Vec3d pidx(c.x()+u, c.y()+v, c.z()+w);
        samples[ns] = grid.transform().indexToWorld(pidx);

        const std::int8_t s = (inside[a] && !inside[b]) ? std::int8_t(+1) : std::int8_t(-1);
        flux[e] = s;
        openvdb::Vec3d g = trilinear_gradient(phi, u, v, w);
        if (len3(g) <= 1.0e-20) {
            if (EDGE_AXIS[e] == 0) g = openvdb::Vec3d(static_cast<double>(s),0,0);
            else if (EDGE_AXIS[e] == 1) g = openvdb::Vec3d(0,static_cast<double>(s),0);
            else g = openvdb::Vec3d(0,0,static_cast<double>(s));
        }
        normals[ns] = normalize3(g);
        ++ns;
    }
    if (ns == 0) return false;

    openvdb::Vec3d centroid(0.0);
    openvdb::Vec3d nsum(0.0);
    for (int i = 0; i < ns; ++i) { centroid += samples[i]; nsum += normals[i]; }
    centroid /= static_cast<double>(ns);

    // FaithC-style regularized QEF: W_i = lambda_d I + lambda_n n n^T,
    // solved in voxel-relative coordinates around the crossing centroid.
    double A[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double bb[3] = {0,0,0};
    const double inv_ns = 1.0 / static_cast<double>(ns);
    for (int i = 0; i < ns; ++i) {
        const openvdb::Vec3d n = normals[i];
        const openvdb::Vec3d pl = (samples[i] - centroid) / h;
        const double nn[3] = {n.x(), n.y(), n.z()};
        const double pp[3] = {pl.x(), pl.y(), pl.z()};
        double W[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                W[r][col] = lambda_n * nn[r] * nn[col] + ((r == col) ? lambda_d : 0.0);
                A[r][col] += inv_ns * W[r][col];
            }
        }
        for (int r = 0; r < 3; ++r) {
            bb[r] += inv_ns * (W[r][0]*pp[0] + W[r][1]*pp[1] + W[r][2]*pp[2]);
        }
    }
    double x[3] = {0,0,0};
    openvdb::Vec3d anchor = centroid;
    if (solve3x3(A, bb, x)) anchor += openvdb::Vec3d(h*x[0],h*x[1],h*x[2]);

    if (clamp_anchor) {
        const openvdb::Vec3d lo = cell_world;
        const openvdb::Vec3d hi = cell_world + openvdb::Vec3d(h,h,h);
        const openvdb::Vec3d before = anchor;
        anchor.x() = std::min(hi.x(), std::max(lo.x(), anchor.x()));
        anchor.y() = std::min(hi.y(), std::max(lo.y(), anchor.y()));
        anchor.z() = std::min(hi.z(), std::max(lo.z(), anchor.z()));

        // FaithC projects anchors that had to be clamped back to the surface.
        // Here the source *is already a scalar field*, so project directly to
        // its trilinear isosurface instead of building a temporary BVH mesh.
        if (len3(anchor - before) > 1.0e-10) {
            for (int it = 0; it < 2; ++it) {
                const double u = std::min(1.0, std::max(0.0, (anchor.x()-lo.x())/h));
                const double v = std::min(1.0, std::max(0.0, (anchor.y()-lo.y())/h));
                const double w = std::min(1.0, std::max(0.0, (anchor.z()-lo.z())/h));
                const double fv = trilinear_value(phi,u,v,w);
                const openvdb::Vec3d g = trilinear_gradient(phi,u,v,w);
                const double gg = dot3(g,g);
                if (gg <= 1.0e-20) break;
                anchor -= g * (fv * h / gg);
                anchor.x() = std::min(hi.x(), std::max(lo.x(), anchor.x()));
                anchor.y() = std::min(hi.y(), std::max(lo.y(), anchor.y()));
                anchor.z() = std::min(hi.z(), std::max(lo.z(), anchor.z()));
            }
        }
    }

    const openvdb::Vec3d navg = normalize3(nsum, normals[0]);

    // Feature importance for direct point budgeting.
    // Normal disagreement preserves corners/creases. QEF displacement helps
    // retain cells where the best anchor moved strongly away from the raw
    // crossing centroid.
    double min_abs_dot = 1.0;
    if (ns >= 2) {
        for (int i = 0; i < ns; ++i) {
            for (int j = i + 1; j < ns; ++j) {
                min_abs_dot = std::min(
                    min_abs_dot,
                    std::abs(dot3(normals[i], normals[j])));
            }
        }
    }
    const double normal_feature = std::min(1.0, std::max(0.0, 1.0 - min_abs_dot));
    const double qef_feature = std::min(
        1.0, std::max(0.0, len3(anchor - centroid) / std::max(0.5 * h, 1.0e-20)));
    const double feature = std::max(normal_feature, 0.35 * qef_feature);

    out.coord = c;
    out.anchor = openvdb::Vec3f(static_cast<float>(anchor.x()), static_cast<float>(anchor.y()), static_cast<float>(anchor.z()));
    out.normal = openvdb::Vec3f(static_cast<float>(navg.x()), static_cast<float>(navg.y()), static_cast<float>(navg.z()));
    out.feature = static_cast<float>(feature);
    out.flux_x = flux[0];
    out.flux_y = flux[4];
    out.flux_z = flux[8];
    std::uint16_t mask = 0;
    for (int e = 0; e < 12; ++e) {
        if (flux[e] != 0) mask |= static_cast<std::uint16_t>(1u << e);
    }
    out.edge_mask = mask;
    out.component_count = 1;
    return true;
}

static inline int lookup_token(const openvdb::Int32Grid::ConstAccessor& acc, const openvdb::Coord& c) {
    return static_cast<int>(acc.getValue(c));
}

static int make_fct_tokens_manifold(
    const openvdb::FloatGrid& grid,
    const openvdb::FloatGrid::ConstAccessor& acc,
    const openvdb::Coord& c,
    double isovalue,
    bool clamp_anchor,
    double lambda_n,
    double lambda_d,
    FCTToken out_tokens[12])
{
    FCTToken base;
    if (!make_fct_token(
            grid, acc, c, isovalue,
            clamp_anchor, lambda_n, lambda_d, base)) {
        return 0;
    }

    // Sample the 8 scalar signs again. This is tiny compared with the QEF work
    // and lets us split the local surface by its face connectivity.
    double phi[8];
    bool inside[8];
    for (int q = 0; q < 8; ++q) {
        const openvdb::Coord p(
            c.x()+CORNER_OFF[q][0],
            c.y()+CORNER_OFF[q][1],
            c.z()+CORNER_OFF[q][2]);
        phi[q] = static_cast<double>(acc.getValue(p)) - isovalue;
        inside[q] = (phi[q] <= 0.0);
    }

    int parent[12];
    for (int e = 0; e < 12; ++e) parent[e] = e;

    auto find_root = [&](int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != x) {
            const int n = parent[x];
            parent[x] = r;
            x = n;
        }
        return r;
    };
    auto unite = [&](int a, int b) {
        int ra = find_root(a), rb = find_root(b);
        if (ra != rb) parent[rb] = ra;
    };

    // Connect crossing edges exactly as the isocontour connects across each
    // cube face. A normal face has 2 crossings. A checkerboard face has 4 and
    // needs a deterministic ambiguity decision; using the bilinear face-center
    // sign guarantees both cells sharing that face choose the same pairing.
    for (int fi = 0; fi < 6; ++fi) {
        int ce[4];
        int n = 0;
        for (int k = 0; k < 4; ++k) {
            const int e = FACE_EDGES[fi][k];
            if ((base.edge_mask & static_cast<std::uint16_t>(1u << e)) != 0) {
                ce[n++] = k; // cyclic slot 0..3
            }
        }

        if (n == 2) {
            unite(FACE_EDGES[fi][ce[0]], FACE_EDGES[fi][ce[1]]);
        } else if (n == 4) {
            const int c0 = FACE_CORNERS[fi][0];
            const int c1 = FACE_CORNERS[fi][1];
            const int c2 = FACE_CORNERS[fi][2];
            const int c3 = FACE_CORNERS[fi][3];
            const double center_phi =
                0.25 * (phi[c0] + phi[c1] + phi[c2] + phi[c3]);
            const bool center_inside = (center_phi <= 0.0);

            // If the center has c0's sign, c0 and c2 are connected through
            // the face center, so contour segments wrap c1 and c3.
            if (center_inside == inside[c0]) {
                unite(FACE_EDGES[fi][0], FACE_EDGES[fi][1]);
                unite(FACE_EDGES[fi][2], FACE_EDGES[fi][3]);
            } else {
                unite(FACE_EDGES[fi][1], FACE_EDGES[fi][2]);
                unite(FACE_EDGES[fi][3], FACE_EDGES[fi][0]);
            }
        }
    }

    int root_to_component[12];
    for (int i = 0; i < 12; ++i) root_to_component[i] = -1;
    std::uint16_t component_masks[12] = {};
    int component_count = 0;

    for (int e = 0; e < 12; ++e) {
        if ((base.edge_mask & static_cast<std::uint16_t>(1u << e)) == 0) continue;
        const int r = find_root(e);
        int ci = root_to_component[r];
        if (ci < 0) {
            ci = component_count++;
            root_to_component[r] = ci;
        }
        component_masks[ci] |= static_cast<std::uint16_t>(1u << e);
    }

    if (component_count <= 0) return 0;

    for (int ci = 0; ci < component_count; ++ci) {
        FCTToken tok = base;

        // IMPORTANT: do not change FaithC geometry here. Each split topology
        // vertex remains at the exact same QEF anchor/normal as v6.16.
        tok.edge_mask = component_masks[ci];
        tok.component_count = static_cast<std::uint8_t>(component_count);

        // Each authoritative global grid edge must still be emitted exactly
        // once, by the topology subvertex containing that local edge.
        tok.flux_x =
            (component_masks[ci] & static_cast<std::uint16_t>(1u << 0))
            ? base.flux_x : std::int8_t(0);
        tok.flux_y =
            (component_masks[ci] & static_cast<std::uint16_t>(1u << 4))
            ? base.flux_y : std::int8_t(0);
        tok.flux_z =
            (component_masks[ci] & static_cast<std::uint16_t>(1u << 8))
            ? base.flux_z : std::int8_t(0);

        out_tokens[ci] = tok;
    }
    return component_count;
}

static inline int lookup_token_edge(
    const openvdb::Int32Grid::ConstAccessor& acc,
    const std::vector<FCTToken>& tokens,
    const openvdb::Coord& c,
    int local_edge)
{
    const int base = static_cast<int>(acc.getValue(c));
    if (base < 0 || static_cast<std::size_t>(base) >= tokens.size()) return -1;

    const int count = std::max(1, static_cast<int>(tokens[base].component_count));
    const std::uint16_t bit = static_cast<std::uint16_t>(1u << local_edge);
    for (int k = 0; k < count; ++k) {
        const int idx = base + k;
        if (idx < 0 || static_cast<std::size_t>(idx) >= tokens.size()) break;
        if (tokens[idx].coord != c) break;
        if ((tokens[idx].edge_mask & bit) != 0) return idx;
    }
    return -1;
}


struct BadEdgeInfoV621 {
    std::uint64_t key = 0;
    std::uint32_t degree = 0;
};

static inline std::uint64_t edge_key_v621(std::int32_t a, std::int32_t b)
{
    const std::uint32_t ua = static_cast<std::uint32_t>(a);
    const std::uint32_t ub = static_cast<std::uint32_t>(b);
    const std::uint32_t lo = std::min(ua, ub);
    const std::uint32_t hi = std::max(ua, ub);
    return (static_cast<std::uint64_t>(lo) << 32) | static_cast<std::uint64_t>(hi);
}

static inline std::int32_t edge_lo_v621(std::uint64_t k)
{
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(k >> 32));
}
static inline std::int32_t edge_hi_v621(std::uint64_t k)
{
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(k & 0xffffffffu));
}

static std::vector<BadEdgeInfoV621> bad_edges_v621(
    const std::vector<Tri3i>& faces,
    int threads,
    std::size_t& degree1,
    std::size_t& degree_gt2,
    std::uint32_t& max_degree)
{
    std::vector<std::uint64_t> edges(faces.size() * 3ULL);
    {
        tbb::global_control gc(
            tbb::global_control::max_allowed_parallelism,
            static_cast<std::size_t>(std::max(1, threads)));
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, faces.size(), 1u << 16),
            [&](const tbb::blocked_range<std::size_t>& r) {
                for (std::size_t i = r.begin(); i != r.end(); ++i) {
                    const auto& f = faces[i];
                    edges[3*i+0] = edge_key_v621(f.a, f.b);
                    edges[3*i+1] = edge_key_v621(f.b, f.c);
                    edges[3*i+2] = edge_key_v621(f.c, f.a);
                }
            });
        tbb::parallel_sort(edges.begin(), edges.end());
    }

    std::vector<BadEdgeInfoV621> bad;
    degree1 = 0;
    degree_gt2 = 0;
    max_degree = 0;

    std::size_t p = 0;
    while (p < edges.size()) {
        std::size_t q = p + 1;
        while (q < edges.size() && edges[q] == edges[p]) ++q;
        const std::size_t count = q - p;
        if (count != 2) {
            BadEdgeInfoV621 e;
            e.key = edges[p];
            e.degree = static_cast<std::uint32_t>(
                std::min<std::size_t>(count, std::numeric_limits<std::uint32_t>::max()));
            bad.push_back(e);
            if (count == 1) ++degree1;
            if (count > 2) ++degree_gt2;
            max_degree = std::max(max_degree, e.degree);
        }
        p = q;
    }
    return bad;
}

static inline bool bad_key_contains_v621(
    const std::unordered_set<std::uint64_t>& s,
    std::int32_t a, std::int32_t b)
{
    return s.find(edge_key_v621(a,b)) != s.end();
}

// Split only vertex fans that are glued together through an edge used by >2
// triangles. New vertices are exact coordinate-identical token clones.
static std::size_t split_nonmanifold_vertex_fans_v621(
    std::vector<FCTToken>& tokens,
    std::vector<Tri3i>& faces,
    const std::vector<BadEdgeInfoV621>& bad)
{
    std::unordered_set<std::uint64_t> high_edges;
    std::unordered_set<std::int32_t> affected_set;
    for (const auto& e : bad) {
        if (e.degree <= 2) continue;
        high_edges.insert(e.key);
        affected_set.insert(edge_lo_v621(e.key));
        affected_set.insert(edge_hi_v621(e.key));
    }
    if (high_edges.empty()) return 0;

    std::vector<std::int32_t> affected(
        affected_set.begin(), affected_set.end());
    std::sort(affected.begin(), affected.end());

    std::unordered_map<std::int32_t, std::size_t> slot;
    slot.reserve(affected.size() * 2 + 1);
    for (std::size_t i = 0; i < affected.size(); ++i) slot[affected[i]] = i;

    std::vector<std::vector<std::int32_t>> incident(affected.size());
    for (std::size_t fi = 0; fi < faces.size(); ++fi) {
        const auto& f = faces[fi];
        const std::int32_t vv[3] = {f.a, f.b, f.c};
        for (int k = 0; k < 3; ++k) {
            auto it = slot.find(vv[k]);
            if (it != slot.end())
                incident[it->second].push_back(static_cast<std::int32_t>(fi));
        }
    }

    std::size_t duplicates = 0;

    for (std::size_t si = 0; si < affected.size(); ++si) {
        const std::int32_t v = affected[si];
        const auto& flist = incident[si];
        const int n = static_cast<int>(flist.size());
        if (n <= 1) continue;

        std::vector<int> parent(n);
        for (int i = 0; i < n; ++i) parent[i] = i;

        auto find_root = [&](int x) {
            int r = x;
            while (parent[r] != r) r = parent[r];
            while (parent[x] != x) {
                const int nx = parent[x];
                parent[x] = r;
                x = nx;
            }
            return r;
        };
        auto unite = [&](int a, int b) {
            const int ra = find_root(a);
            const int rb = find_root(b);
            if (ra != rb) parent[rb] = ra;
        };

        // For each GOOD edge incident to v, its two incident faces belong to
        // one continuous local fan. Never union across a known >2 edge.
        std::unordered_map<std::int32_t, int> first_face_by_other;
        first_face_by_other.reserve(static_cast<std::size_t>(n) * 2 + 1);

        for (int li = 0; li < n; ++li) {
            const Tri3i& f = faces[static_cast<std::size_t>(flist[li])];
            const std::int32_t vv[3] = {f.a, f.b, f.c};
            for (int k = 0; k < 3; ++k) {
                if (vv[k] != v) continue;
                const std::int32_t u1 = vv[(k+1)%3];
                const std::int32_t u2 = vv[(k+2)%3];
                for (std::int32_t u : {u1, u2}) {
                    if (bad_key_contains_v621(high_edges, v, u)) continue;
                    auto it = first_face_by_other.find(u);
                    if (it == first_face_by_other.end()) {
                        first_face_by_other.emplace(u, li);
                    } else {
                        unite(li, it->second);
                    }
                }
                break;
            }
        }

        std::unordered_map<int, int> root_component;
        std::vector<int> comp(n, -1);
        int ncomp = 0;
        for (int li = 0; li < n; ++li) {
            const int r = find_root(li);
            auto it = root_component.find(r);
            if (it == root_component.end()) {
                root_component.emplace(r, ncomp);
                comp[li] = ncomp++;
            } else {
                comp[li] = it->second;
            }
        }
        if (ncomp <= 1) continue;

        std::vector<std::int32_t> comp_vertex(ncomp, v);
        for (int ci = 1; ci < ncomp; ++ci) {
            if (v < 0 || static_cast<std::size_t>(v) >= tokens.size())
                throw std::runtime_error("FaithC v6.21 fan split: vertex index out of range");
            if (tokens.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
                throw std::runtime_error("FaithC v6.21 fan split: too many vertices");
            comp_vertex[ci] = static_cast<std::int32_t>(tokens.size());
            tokens.push_back(tokens[static_cast<std::size_t>(v)]);
            ++duplicates;
        }

        for (int li = 0; li < n; ++li) {
            const int ci = comp[li];
            if (ci <= 0) continue;
            Tri3i& f = faces[static_cast<std::size_t>(flist[li])];
            const std::int32_t nv = comp_vertex[ci];
            if (f.a == v) f.a = nv;
            if (f.b == v) f.b = nv;
            if (f.c == v) f.c = nv;
        }
    }

    return duplicates;
}

struct BoundaryDirectedV621 {
    std::int32_t a = -1; // direction as used by existing triangle
    std::int32_t b = -1;
};

// Cap only tiny SIMPLE closed boundary loops. This is a last-resort closure for
// degree-1 leftovers after exact topology splitting. The boundary coordinates
// themselves are untouched; one center vertex is added per tiny loop.
static std::size_t cap_tiny_boundary_loops_v621(
    std::vector<FCTToken>& tokens,
    std::vector<Tri3i>& faces,
    const std::vector<BadEdgeInfoV621>& bad,
    double max_diameter)
{
    std::unordered_set<std::uint64_t> boundary;
    for (const auto& e : bad) if (e.degree == 1) boundary.insert(e.key);
    if (boundary.empty()) return 0;

    std::unordered_map<std::uint64_t, BoundaryDirectedV621> directed;
    directed.reserve(boundary.size() * 2 + 1);

    for (const auto& f : faces) {
        const std::int32_t a[3] = {f.a, f.b, f.c};
        const std::int32_t b[3] = {f.b, f.c, f.a};
        for (int k = 0; k < 3; ++k) {
            const std::uint64_t key = edge_key_v621(a[k], b[k]);
            if (boundary.find(key) == boundary.end()) continue;
            directed[key] = BoundaryDirectedV621{a[k], b[k]};
        }
    }

    std::unordered_map<std::int32_t, std::vector<std::int32_t>> adj;
    adj.reserve(boundary.size() * 2 + 1);
    for (const auto key : boundary) {
        const std::int32_t a = edge_lo_v621(key);
        const std::int32_t b = edge_hi_v621(key);
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    std::unordered_set<std::int32_t> visited;
    std::size_t loops_capped = 0;

    for (const auto& kv : adj) {
        const std::int32_t seed = kv.first;
        if (visited.find(seed) != visited.end()) continue;

        std::vector<std::int32_t> stack{seed};
        std::vector<std::int32_t> verts;
        std::unordered_set<std::int32_t> component_set;
        bool simple = true;

        while (!stack.empty()) {
            const std::int32_t v = stack.back();
            stack.pop_back();
            if (!visited.insert(v).second) continue;
            verts.push_back(v);
            component_set.insert(v);
            const auto it = adj.find(v);
            if (it == adj.end() || it->second.size() != 2) simple = false;
            if (it != adj.end()) {
                for (const auto u : it->second) {
                    if (visited.find(u) == visited.end()) stack.push_back(u);
                }
            }
        }

        if (!simple || verts.size() < 3 || verts.size() > 128) continue;

        std::vector<std::uint64_t> component_edges;
        for (const auto key : boundary) {
            const std::int32_t a = edge_lo_v621(key);
            const std::int32_t b = edge_hi_v621(key);
            if (component_set.find(a) != component_set.end() &&
                component_set.find(b) != component_set.end()) {
                component_edges.push_back(key);
            }
        }
        if (component_edges.size() != verts.size()) continue;

        openvdb::Vec3d center(0.0);
        openvdb::Vec3d nsum(0.0);
        openvdb::Vec3d bmin(
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity());
        openvdb::Vec3d bmax(
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity());

        bool valid = true;
        for (const auto vi : verts) {
            if (vi < 0 || static_cast<std::size_t>(vi) >= tokens.size()) {
                valid = false;
                break;
            }
            const auto& t = tokens[static_cast<std::size_t>(vi)];
            const openvdb::Vec3d p(t.anchor.x(), t.anchor.y(), t.anchor.z());
            center += p;
            nsum += openvdb::Vec3d(t.normal.x(), t.normal.y(), t.normal.z());
            bmin.x() = std::min(bmin.x(), p.x());
            bmin.y() = std::min(bmin.y(), p.y());
            bmin.z() = std::min(bmin.z(), p.z());
            bmax.x() = std::max(bmax.x(), p.x());
            bmax.y() = std::max(bmax.y(), p.y());
            bmax.z() = std::max(bmax.z(), p.z());
        }
        if (!valid) continue;

        const double diameter = len3(bmax - bmin);
        if (!(diameter <= max_diameter)) continue;

        center /= static_cast<double>(verts.size());
        const openvdb::Vec3d navg = normalize3(nsum, openvdb::Vec3d(0,0,1));

        FCTToken ct = tokens[static_cast<std::size_t>(verts[0])];
        ct.anchor = openvdb::Vec3f(
            static_cast<float>(center.x()),
            static_cast<float>(center.y()),
            static_cast<float>(center.z()));
        ct.normal = openvdb::Vec3f(
            static_cast<float>(navg.x()),
            static_cast<float>(navg.y()),
            static_cast<float>(navg.z()));
        ct.flux_x = ct.flux_y = ct.flux_z = 0;
        ct.edge_mask = 0;
        ct.component_count = 1;

        if (tokens.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            throw std::runtime_error("FaithC v6.21 boundary cap: too many vertices");
        const std::int32_t ci = static_cast<std::int32_t>(tokens.size());
        tokens.push_back(ct);

        for (const auto key : component_edges) {
            const auto it = directed.find(key);
            if (it == directed.end()) {
                valid = false;
                break;
            }
            // Reverse existing boundary direction for consistent cap winding.
            faces.push_back(Tri3i{it->second.b, it->second.a, ci});
        }
        if (valid) ++loops_capped;
    }

    return loops_capped;
}

struct FinalizeStatsV621 {
    std::size_t bad_before = 0;
    std::size_t degree1_before = 0;
    std::size_t degree_gt2_before = 0;
    std::uint32_t max_degree_before = 0;

    std::size_t fan_duplicates = 0;

    std::size_t bad_after_split = 0;
    std::size_t degree1_after_split = 0;
    std::size_t degree_gt2_after_split = 0;
    std::uint32_t max_degree_after_split = 0;

    std::size_t loops_capped = 0;

    std::size_t bad_final = 0;
    std::size_t degree1_final = 0;
    std::size_t degree_gt2_final = 0;
    std::uint32_t max_degree_final = 0;
};

static FinalizeStatsV621 finalize_faithc_topology_v621(
    std::vector<FCTToken>& tokens,
    std::vector<Tri3i>& faces,
    double voxel_size,
    int threads)
{
    FinalizeStatsV621 st;

    std::size_t d1 = 0, dgt = 0;
    std::uint32_t md = 0;
    auto bad = bad_edges_v621(faces, threads, d1, dgt, md);
    st.bad_before = bad.size();
    st.degree1_before = d1;
    st.degree_gt2_before = dgt;
    st.max_degree_before = md;

    // Up to three local fan-split rounds. Usually one is sufficient.
    for (int round = 0; round < 3 && !bad.empty(); ++round) {
        const std::size_t dup =
            split_nonmanifold_vertex_fans_v621(tokens, faces, bad);
        st.fan_duplicates += dup;
        if (dup == 0) break;

        bad = bad_edges_v621(faces, threads, d1, dgt, md);
        if (dgt == 0) break;
    }

    st.bad_after_split = bad.size();
    st.degree1_after_split = d1;
    st.degree_gt2_after_split = dgt;
    st.max_degree_after_split = md;

    // Only cap tiny closed boundary loops, <= ~12 final voxels across.
    if (d1 > 0) {
        st.loops_capped = cap_tiny_boundary_loops_v621(
            tokens, faces, bad, 12.0 * voxel_size);
        if (st.loops_capped > 0) {
            bad = bad_edges_v621(faces, threads, d1, dgt, md);
        }
    }

    st.bad_final = bad.size();
    st.degree1_final = d1;
    st.degree_gt2_final = dgt;
    st.max_degree_final = md;
    return st;
}

static bool normal_split_02(
    const FCTToken& t0, const FCTToken& t1, const FCTToken& t2, const FCTToken& t3,
    bool use_abs)
{
    const openvdb::Vec3d p[4] = {
        v3(t0.anchor.x(),t0.anchor.y(),t0.anchor.z()), v3(t1.anchor.x(),t1.anchor.y(),t1.anchor.z()),
        v3(t2.anchor.x(),t2.anchor.y(),t2.anchor.z()), v3(t3.anchor.x(),t3.anchor.y(),t3.anchor.z())
    };
    const openvdb::Vec3d n[4] = {
        v3(t0.normal.x(),t0.normal.y(),t0.normal.z()), v3(t1.normal.x(),t1.normal.y(),t1.normal.z()),
        v3(t2.normal.x(),t2.normal.y(),t2.normal.z()), v3(t3.normal.x(),t3.normal.y(),t3.normal.z())
    };
    static const int pat[2][2][3] = {
        {{0,1,2},{0,2,3}},
        {{0,1,3},{1,2,3}},
    };
    double score[2] = {0.0,0.0};
    for (int s = 0; s < 2; ++s) {
        for (int tr = 0; tr < 2; ++tr) {
            const int a=pat[s][tr][0], b=pat[s][tr][1], c=pat[s][tr][2];
            const openvdb::Vec3d gn = normalize3(cross3(p[b]-p[a], p[c]-p[a]), openvdb::Vec3d(0.0));
            for (int q : {a,b,c}) {
                double d = dot3(gn, n[q]);
                if (use_abs) d = std::abs(d);
                score[s] += d / 6.0;
            }
        }
    }
    return score[0] > score[1]; // FaithC uses strict >
}

static bool length_split_02(const FCTToken& t0, const FCTToken& t1, const FCTToken& t2, const FCTToken& t3) {
    const openvdb::Vec3d p0=v3(t0.anchor.x(),t0.anchor.y(),t0.anchor.z()), p1=v3(t1.anchor.x(),t1.anchor.y(),t1.anchor.z()), p2=v3(t2.anchor.x(),t2.anchor.y(),t2.anchor.z()), p3=v3(t3.anchor.x(),t3.anchor.y(),t3.anchor.z());
    return len3(p2-p0) <= len3(p3-p1);
}

static double angle_between(const openvdb::Vec3d& a, const openvdb::Vec3d& b) {
    const openvdb::Vec3d an = normalize3(a, openvdb::Vec3d(0.0));
    const openvdb::Vec3d bn = normalize3(b, openvdb::Vec3d(0.0));
    return std::atan2(len3(cross3(an,bn)), dot3(an,bn));
}

static bool angle_split_02(const FCTToken& t0, const FCTToken& t1, const FCTToken& t2, const FCTToken& t3) {
    const openvdb::Vec3d p0=v3(t0.anchor.x(),t0.anchor.y(),t0.anchor.z()), p1=v3(t1.anchor.x(),t1.anchor.y(),t1.anchor.z()), p2=v3(t2.anchor.x(),t2.anchor.y(),t2.anchor.z()), p3=v3(t3.anchor.x(),t3.anchor.y(),t3.anchor.z());
    const openvdb::Vec3d e01=normalize3(p1-p0,openvdb::Vec3d(0.0));
    const openvdb::Vec3d e12=normalize3(p2-p1,openvdb::Vec3d(0.0));
    const openvdb::Vec3d e23=normalize3(p3-p2,openvdb::Vec3d(0.0));
    const openvdb::Vec3d e30=normalize3(p0-p3,openvdb::Vec3d(0.0));
    const double a0=angle_between(e01,e30), a1=angle_between(e12,e01);
    const double a2=angle_between(e23,e12), a3=angle_between(e30,e23);
    return (a0+a2) < (a1+a3);
}

} // namespace


// ---------------------------------------------------------------------------------------------------------------
// artlab: WTiVo's pybind11 SparseUDF as plain C++ (same steps and constants; arrays are std::vectors, stats a struct).
// ---------------------------------------------------------------------------------------------------------------
#include "wtivo.h"

namespace wtivo {

struct SparseUDF::Impl {
    openvdb::FloatGrid::Ptr grid;
    double build_seconds = 0.0;
};

SparseUDF::SparseUDF(const std::vector<float>& points, const std::vector<int32_t>& tris, double voxel_size,
                     float band_voxels, int threads, bool signed_level_set)
    : p_(new Impl) {
    if (!(voxel_size > 0.0)) throw std::runtime_error("SparseUDF: voxel_size must be > 0");
    if (!(band_voxels > 1.0f)) throw std::runtime_error("SparseUDF: band_voxels must be > 1");
    openvdb::initialize();
    const std::size_t np = points.size() / 3, nf = tris.size() / 3;
    std::vector<openvdb::Vec3s> vp(np);
    std::vector<openvdb::Vec3I> vt(nf);
    const auto t0 = Clock::now();
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, static_cast<std::size_t>(std::max(1, threads)));
    tbb::parallel_for(tbb::blocked_range<std::size_t>(0, np, 1u << 16), [&](const auto& r) {
        for (std::size_t i = r.begin(); i != r.end(); ++i) vp[i] = openvdb::Vec3s(points[3*i], points[3*i+1], points[3*i+2]);
    });
    for (std::size_t i = 0; i < nf; ++i) {
        const int32_t a = tris[3*i], b = tris[3*i+1], c = tris[3*i+2];
        if (a < 0 || b < 0 || c < 0 || (std::size_t)a >= np || (std::size_t)b >= np || (std::size_t)c >= np)
            throw std::runtime_error("SparseUDF: triangle index out of range");
        vt[i] = openvdb::Vec3I(a, b, c);
    }
    auto xform = openvdb::math::Transform::createLinearTransform(voxel_size);
    if (signed_level_set) {
        p_->grid = openvdb::tools::meshToLevelSet<openvdb::FloatGrid>(*xform, vp, vt, band_voxels);
    } else {
        const std::vector<openvdb::Vec4I> no_quads;
        p_->grid = openvdb::tools::meshToUnsignedDistanceField<openvdb::FloatGrid>(*xform, vp, vt, no_quads, band_voxels);
    }
    if (!p_->grid) throw std::runtime_error("SparseUDF: OpenVDB returned a null grid");
    p_->build_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
}

SparseUDF::~SparseUDF() = default;
double SparseUDF::build_seconds() const { return p_->build_seconds; }
size_t SparseUDF::active_voxels() const { return p_->grid->activeVoxelCount(); }
size_t SparseUDF::memory_bytes() const { return p_->grid->memUsage(); }

Mesh SparseUDF::faithc_mesh(double isovalue, const FaithcOptions& o, int threads, FaithcStats& st) const {
    const auto& grid_ = p_->grid;
    const std::string& mode = o.tri_mode;
    if (mode != "auto" && mode != "simple_02" && mode != "simple_13" && mode != "length" && mode != "angle" &&
        mode != "normal" && mode != "normal_abs")
        throw std::runtime_error("faithc_mesh: unknown triangulation mode");
    using LeafT = openvdb::FloatGrid::TreeType::LeafNodeType;
    std::vector<const LeafT*> leaves;
    leaves.reserve(grid_->tree().leafCount());
    for (auto it = grid_->tree().cbeginLeaf(); it; ++it) leaves.push_back(&(*it));
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, static_cast<std::size_t>(std::max(1, threads)));

    std::vector<FCTToken> tokens;
    {
        const auto te0 = Clock::now();
        tbb::enumerable_thread_specific<std::vector<FCTToken>> tls;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, leaves.size(), 16), [&](const auto& r) {
            auto& local = tls.local();
            auto acc = grid_->getConstAccessor();
            for (std::size_t li = r.begin(); li != r.end(); ++li) {
                for (auto vit = leaves[li]->cbeginValueOn(); vit; ++vit) {
                    FCTToken sub[12];
                    const int nsub = make_fct_tokens_manifold(*grid_, acc, vit.getCoord(), isovalue, o.clamp_anchors,
                                                              o.lambda_n, o.lambda_d, sub);
                    for (int si = 0; si < nsub; ++si) local.push_back(sub[si]);
                }
            }
        });
        std::size_t total = 0;
        for (auto& l : tls) total += l.size();
        tokens.reserve(total);
        for (auto& l : tls) {
            tokens.insert(tokens.end(), l.begin(), l.end());
            std::vector<FCTToken>().swap(l);
        }
        st.encode_s = std::chrono::duration<double>(Clock::now() - te0).count();
    }
    Mesh out;
    if (tokens.empty()) return out;

    // Sparse coordinate -> FIRST token index of each cell (a split cell has several subtokens).
    auto token_grid = openvdb::Int32Grid::create(std::int32_t(-1));
    {
        auto wacc = token_grid->getAccessor();
        std::size_t i = 0;
        while (i < tokens.size()) {
            if (i > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
                throw std::runtime_error("faithc_mesh: too many topology vertices for int32");
            const int count = std::max(1, static_cast<int>(tokens[i].component_count));
            wacc.setValueOn(tokens[i].coord, static_cast<std::int32_t>(i));
            ++st.active_cells;
            if (count > 1) ++st.split_cells;
            i += static_cast<std::size_t>(count);
        }
    }
    st.topology_vertices = tokens.size();

    // The four cells around a crossing grid edge and the edge's local number in each (WTiVo, verbatim).
    auto incident_cells = [](const FCTToken& owner, int axis, openvdb::Coord qc[4], int local_edge[4]) {
        const int ix = owner.coord.x(), iy = owner.coord.y(), iz = owner.coord.z();
        if (axis == 0) {
            qc[0]=openvdb::Coord(ix,iy,iz); qc[1]=openvdb::Coord(ix,iy,iz-1);
            qc[2]=openvdb::Coord(ix,iy-1,iz-1); qc[3]=openvdb::Coord(ix,iy-1,iz);
            local_edge[0]=0; local_edge[1]=2; local_edge[2]=3; local_edge[3]=1;
        } else if (axis == 1) {
            qc[0]=openvdb::Coord(ix-1,iy,iz); qc[1]=openvdb::Coord(ix-1,iy,iz-1);
            qc[2]=openvdb::Coord(ix,iy,iz-1); qc[3]=openvdb::Coord(ix,iy,iz);
            local_edge[0]=5; local_edge[1]=7; local_edge[2]=6; local_edge[3]=4;
        } else {
            qc[0]=openvdb::Coord(ix-1,iy,iz); qc[1]=openvdb::Coord(ix,iy,iz);
            qc[2]=openvdb::Coord(ix,iy-1,iz); qc[3]=openvdb::Coord(ix-1,iy-1,iz);
            local_edge[0]=9; local_edge[1]=8; local_edge[2]=10; local_edge[3]=11;
        }
    };

    const auto td0 = Clock::now();
    std::vector<Tri3i> faces;
    {
        tbb::enumerable_thread_specific<std::vector<Tri3i>> face_tls;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, tokens.size(), 1u << 14), [&](const auto& r) {
            auto& local = face_tls.local();
            auto idxacc = token_grid->getConstAccessor();
            for (std::size_t ti = r.begin(); ti != r.end(); ++ti) {
                const FCTToken& owner = tokens[ti];
                const std::int8_t fl[3] = {owner.flux_x, owner.flux_y, owner.flux_z};
                for (int axis = 0; axis < 3; ++axis) {
                    if (fl[axis] == 0) continue;
                    openvdb::Coord qc[4];
                    int le[4];
                    incident_cells(owner, axis, qc, le);
                    int q[4] = {lookup_token_edge(idxacc, tokens, qc[0], le[0]), lookup_token_edge(idxacc, tokens, qc[1], le[1]),
                                lookup_token_edge(idxacc, tokens, qc[2], le[2]), lookup_token_edge(idxacc, tokens, qc[3], le[3])};
                    if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
                    // FaithC: edge_incident_cubes is CW; positive flux flips order.
                    if (fl[axis] > 0) { std::swap(q[0], q[3]); std::swap(q[1], q[2]); }
                    bool split02 = true;
                    const FCTToken &t0 = tokens[q[0]], &t1 = tokens[q[1]], &t2 = tokens[q[2]], &t3 = tokens[q[3]];
                    if (mode == "simple_13") split02 = false;
                    else if (mode == "simple_02") split02 = true;
                    else if (mode == "length") split02 = length_split_02(t0, t1, t2, t3);
                    else if (mode == "angle") split02 = angle_split_02(t0, t1, t2, t3);
                    else if (mode == "normal") split02 = normal_split_02(t0, t1, t2, t3, false);
                    else split02 = normal_split_02(t0, t1, t2, t3, true);  // auto or normal_abs
                    if (split02) {
                        local.push_back(Tri3i{q[0], q[1], q[2]});
                        local.push_back(Tri3i{q[0], q[2], q[3]});
                    } else {
                        local.push_back(Tri3i{q[0], q[1], q[3]});
                        local.push_back(Tri3i{q[1], q[2], q[3]});
                    }
                }
            }
        });
        std::size_t total = 0;
        for (auto& l : face_tls) total += l.size();
        faces.reserve(total);
        for (auto& l : face_tls) {
            faces.insert(faces.end(), l.begin(), l.end());
            std::vector<Tri3i>().swap(l);
        }
    }
    st.quads = faces.size() / 2;

    const FinalizeStatsV621 fs = finalize_faithc_topology_v621(tokens, faces, grid_->voxelSize().x(), threads);
    st.bad_before = fs.bad_before;
    st.fan_duplicates = fs.fan_duplicates;
    st.bad_after_split = fs.bad_after_split;
    st.loops_capped = fs.loops_capped;
    st.bad_final = fs.bad_final;

    // Output only anchors used by a face (official FaithC decoder behaviour).
    std::vector<std::int32_t> remap(tokens.size(), -1);
    for (const auto& f : faces) remap[f.a] = remap[f.b] = remap[f.c] = -2;
    std::int32_t used = 0;
    for (auto& r : remap) if (r == -2) r = used++;
    out.v.resize((std::size_t)used * 3);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t ni = remap[i];
        if (ni < 0) continue;
        out.v[3*ni] = tokens[i].anchor.x(); out.v[3*ni+1] = tokens[i].anchor.y(); out.v[3*ni+2] = tokens[i].anchor.z();
    }
    out.f.resize(faces.size() * 3);
    for (std::size_t i = 0; i < faces.size(); ++i) {
        out.f[3*i] = remap[faces[i].a]; out.f[3*i+1] = remap[faces[i].b]; out.f[3*i+2] = remap[faces[i].c];
    }
    st.decode_s = std::chrono::duration<double>(Clock::now() - td0).count();
    return out;
}

std::vector<double> SparseUDF::point_budget(double isovalue, size_t target_points, const FaithcOptions& o,
                                            double feature_weight, int threads, BudgetStats& st) const {
    const auto& grid_ = p_->grid;
    using LeafT = openvdb::FloatGrid::TreeType::LeafNodeType;
    std::vector<const LeafT*> leaves;
    leaves.reserve(grid_->tree().leafCount());
    for (auto it = grid_->tree().cbeginLeaf(); it; ++it) leaves.push_back(&(*it));
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, static_cast<std::size_t>(std::max(1, threads)));

    std::vector<BudgetCandidate> points;
    {
        const auto te0 = Clock::now();
        tbb::enumerable_thread_specific<std::vector<BudgetCandidate>> tls;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, leaves.size(), 16), [&](const auto& r) {
            auto& local = tls.local();
            auto acc = grid_->getConstAccessor();
            for (std::size_t li = r.begin(); li != r.end(); ++li) {
                for (auto vit = leaves[li]->cbeginValueOn(); vit; ++vit) {
                    FCTToken tok;
                    if (!make_fct_token(*grid_, acc, vit.getCoord(), isovalue, o.clamp_anchors, o.lambda_n, o.lambda_d, tok))
                        continue;
                    BudgetCandidate p;
                    p.anchor = tok.anchor;
                    p.feature = tok.feature;
                    p.hash = budget_coord_hash(tok.coord);
                    local.push_back(p);
                }
            }
        });
        std::size_t total = 0;
        for (auto& l : tls) total += l.size();
        points.reserve(total);
        for (auto& l : tls) {
            points.insert(points.end(), l.begin(), l.end());
            std::vector<BudgetCandidate>().swap(l);
        }
        st.encode_s = std::chrono::duration<double>(Clock::now() - te0).count();
    }
    st.candidates = points.size();
    for (const auto& p : points) if (p.feature >= 0.15f) ++st.strong_before;
    const std::size_t target = std::min(points.size(), target_points);
    const auto ts0 = Clock::now();
    if (target < points.size()) {
        auto better = [&](const BudgetCandidate& a, const BudgetCandidate& b) {
            return budget_candidate_score(a, feature_weight) > budget_candidate_score(b, feature_weight);
        };
        std::nth_element(points.begin(), points.begin() + target, points.end(), better);
        points.resize(target);
    }
    st.select_s = std::chrono::duration<double>(Clock::now() - ts0).count();
    st.selected = points.size();
    std::vector<double> out(points.size() * 3);
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (points[i].feature >= 0.15f) ++st.strong_after;
        out[3*i] = points[i].anchor.x(); out[3*i+1] = points[i].anchor.y(); out[3*i+2] = points[i].anchor.z();
    }
    return out;
}

std::vector<uint8_t> SparseUDF::tet_labels(const std::vector<double>& V, const std::vector<int32_t>& T,
                                           double threshold, int threads) const {
    const auto& grid_ = p_->grid;
    const std::size_t nv = V.size() / 3, nt = T.size() / 4;
    std::vector<uint8_t> L(nt);
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, static_cast<std::size_t>(std::max(1, threads)));
    tbb::parallel_for(tbb::blocked_range<std::size_t>(0, nt, 1u << 15), [&](const auto& r) {
        auto acc = grid_->getConstAccessor();
        openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor, openvdb::tools::BoxSampler> sampler(acc, grid_->transform());
        for (std::size_t i = r.begin(); i != r.end(); ++i) {
            double c[3] = {0, 0, 0};
            for (int q = 0; q < 4; ++q) {
                const std::int32_t vi = T[4*i + q];
                if (vi < 0 || (std::size_t)vi >= nv) throw std::runtime_error("tet_labels: tet index out of range");
                for (int k = 0; k < 3; ++k) c[k] += V[3*(std::size_t)vi + k];
            }
            const float d = sampler.wsSample(openvdb::Vec3R(0.25 * c[0], 0.25 * c[1], 0.25 * c[2]));
            L[i] = (static_cast<double>(d) <= threshold) ? 0 : 1;
        }
    });
    return L;
}

std::vector<float> SparseUDF::sample(const std::vector<float>& P, int threads) const {
    const auto& grid_ = p_->grid;
    std::vector<float> out(P.size() / 3);
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, static_cast<std::size_t>(std::max(1, threads)));
    tbb::parallel_for(tbb::blocked_range<std::size_t>(0, out.size(), 1u << 15), [&](const auto& r) {
        auto acc = grid_->getConstAccessor();
        openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor, openvdb::tools::BoxSampler> s(acc, grid_->transform());
        for (std::size_t i = r.begin(); i != r.end(); ++i) out[i] = s.wsSample(openvdb::Vec3R(P[3*i], P[3*i+1], P[3*i+2]));
    });
    return out;
}

}  // namespace wtivo
