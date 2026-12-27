// hi3d.cpp — Hi3D's mesh side (see hi3d_mesh.h).
#include "hi3d_mesh.h"

#include "flexicubes_tables.h"
#include "hi3d_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

// Fast Quadric Mesh Simplification (MIT) as vendored by pixal3d.cpp. The header defines plain functions and globals
// that trellis_core already compiles once, so it is included into a namespace of our own.
#include <float.h>
#include <map>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
namespace hi3d_fqms {
#include "Simplify.h"
}
#undef loopi
#undef loopj
#undef loopk

namespace hi3d {

namespace {

using V3 = std::array<double, 3>;
V3 sub(V3 a, V3 b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
V3 cross(V3 a, V3 b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(V3 a) { return std::sqrt(dot(a, a)); }

uint64_t key3(int x, int y, int z) { return ((uint64_t)(uint32_t)(x + 1) << 42) | ((uint64_t)(uint32_t)(y + 1) << 21) | (uint64_t)(uint32_t)(z + 1); }
uint64_t key2(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

const int kCorner[8][3] = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 }, { 0, 0, 1 }, { 1, 0, 1 }, { 0, 1, 1 }, { 1, 1, 1 } };
const int kCubeEdges[24] = { 0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4 };

} // namespace

Mesh extract(const Decoded& d) {
    const int R = d.resolution;
    const size_t M = d.coords.size();
    // voxels in index order (x * R + y) * R + z: the quads' winding relies on it
    std::vector<size_t> ord(M);
    std::iota(ord.begin(), ord.end(), 0);
    auto lin = [&](size_t i) { const auto& c = d.coords[i]; return ((int64_t)c[0] * R + c[1]) * R + c[2]; };
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return lin(a) < lin(b); });

    // cube corners -> shared vertices, attributes averaged (sparse_cube2verts)
    std::unordered_map<uint64_t, int> vid;
    vid.reserve(M * 2);
    std::vector<int> cube((size_t)M * 8);
    std::vector<std::array<int, 3>> vcoord;
    std::vector<double> acc;                                // per vertex: sign prob, sdf, deform xyz, count
    for (size_t j = 0; j < M; ++j) {
        const size_t i = ord[j];
        const auto& c = d.coords[i];
        for (int k = 0; k < 8; ++k) {
            const int x = c[0] + kCorner[k][0], y = c[1] + kCorner[k][1], z = c[2] + kCorner[k][2];
            auto [it, fresh] = vid.emplace(key3(x, y, z), (int)vcoord.size());
            if (fresh) { vcoord.push_back({ x, y, z }); acc.resize(acc.size() + 6, 0.0); }
            const int v = it->second;
            cube[j * 8 + k] = v;
            double* a = &acc[(size_t)v * 6];
            a[0] += 1.0 / (1.0 + std::exp(-(double)d.sign_logits[i * 8 + k]));
            a[1] += d.sdf[i * 8 + k];
            for (int t = 0; t < 3; ++t) a[2 + t] += d.deform[i * 24 + k * 3 + t];
            a[5] += 1;
        }
    }
    const size_t V = vcoord.size();
    std::vector<double> s(V);
    std::vector<V3> pos(V);
    for (size_t v = 0; v < V; ++v) {
        const double* a = &acc[v * 6];
        const double n = a[5];
        s[v] = (a[0] / n >= 0.5 ? 1.0 : -1.0) * std::fabs(a[1] / n);
        for (int t = 0; t < 3; ++t) pos[v][t] = vcoord[v][t] + a[2 + t] / n;
    }
    std::vector<uint8_t> occ(V);
    for (size_t v = 0; v < V; ++v) occ[v] = s[v] < 0;

    // surface cubes and their case ids
    std::vector<size_t> surf;
    std::vector<int> cases;
    for (size_t j = 0; j < M; ++j) {
        int n = 0, cs = 0;
        for (int k = 0; k < 8; ++k) if (occ[cube[j * 8 + k]]) { n++; cs |= 1 << k; }
        if (n > 0 && n < 8) { surf.push_back(j); cases.push_back(cs); }
    }
    Mesh out;
    if (surf.empty()) return out;
    const size_t S = surf.size();
    // ambiguous cases (FlexiCubes _get_case_id_sparse): invert when the neighbour named by check_table is ambiguous too
    {
        std::unordered_map<uint64_t, size_t> problem;          // coord -> surf index, within-range ambiguous cubes
        auto coord_of = [&](size_t si) { return d.coords[ord[surf[si]]]; };
        for (size_t si = 0; si < S; ++si) {
            const int16_t* pc = kCheckTable[cases[si]];
            if (pc[0] != 1) continue;
            const auto c = coord_of(si);
            const int ax = c[0] + pc[1], ay = c[1] + pc[2], az = c[2] + pc[3];
            if (ax < 0 || ay < 0 || az < 0 || ax >= R || ay >= R || az >= R) continue;
            problem.emplace(key3(c[0], c[1], c[2]), si);
        }
        std::vector<int> inv;
        for (auto& [k, si] : problem) {
            const int16_t* pc = kCheckTable[cases[si]];
            const auto c = coord_of(si);
            if (problem.count(key3(c[0] + pc[1], c[1] + pc[2], c[2] + pc[3]))) inv.push_back((int)si);
        }
        for (int si : inv) cases[si] = kCheckTable[cases[si]][4];
    }
    // surface edges (_identify_surf_edges): unique (a, b) pairs over the surface cubes, with occurrence counts
    std::unordered_map<uint64_t, int> eid;
    std::vector<std::array<int, 2>> edges;
    std::vector<int> ecount;
    std::vector<int> cube_edge((size_t)S * 12);
    for (size_t si = 0; si < S; ++si)
        for (int e = 0; e < 12; ++e) {
            const int a = cube[surf[si] * 8 + kCubeEdges[2 * e]], b = cube[surf[si] * 8 + kCubeEdges[2 * e + 1]];
            auto [it, fresh] = eid.emplace(key2(a, b), (int)edges.size());
            if (fresh) { edges.push_back({ a, b }); ecount.push_back(0); }
            ecount[it->second]++;
            cube_edge[si * 12 + e] = it->second;
        }
    auto is_surf = [&](int e) { return occ[edges[e][0]] != occ[edges[e][1]]; };
    auto crossing = [&](int e) {                               // _linear_interp: (x0 s1 - x1 s0) / (s1 - s0)
        const int a = edges[e][0], b = edges[e][1];
        const double s0 = s[a], s1 = s[b];
        V3 r;
        for (int t = 0; t < 3; ++t) r[t] = (pos[a][t] * s1 - pos[b][t] * s0) / (s1 - s0);
        return r;
    };
    // dual vertices (_compute_vd): one per edge group of the case, at the mean of its edges' crossings
    std::vector<int> vd_of((size_t)S * 12, -1);
    for (size_t si = 0; si < S; ++si) {
        const int cs = cases[si];
        for (int g = 0; g < kNumVdTable[cs]; ++g) {
            V3 sum = { 0, 0, 0 };
            int n = 0;
            const int vd = (int)out.nv();
            for (int t = 0; t < 7; ++t) {
                const int e = kDmcTable[cs][g][t];
                if (e < 0) continue;
                const V3 x = crossing(cube_edge[si * 12 + e]);
                for (int q = 0; q < 3; ++q) sum[q] += x[q];
                n++;
                vd_of[si * 12 + e] = vd;
            }
            for (int q = 0; q < 3; ++q) out.v.push_back((float)(sum[q] / std::max(n, 1)));
        }
    }
    // quads around every surface edge shared by four surface cubes, in cube order (_triangulate)
    std::unordered_map<int, std::array<int, 5>> quads;        // edge -> 4 vd ids + fill count
    for (size_t si = 0; si < S; ++si)
        for (int e = 0; e < 12; ++e) {
            const int ge = cube_edge[si * 12 + e];
            if (ecount[ge] != 4 || !is_surf(ge)) continue;
            auto& q = quads[ge];
            if (q[4] < 4) q[q[4]++] = vd_of[si * 12 + e];
        }
    std::vector<int> qe;
    qe.reserve(quads.size());
    for (auto& [e, q] : quads) qe.push_back(e);
    std::sort(qe.begin(), qe.end());
    for (int e : qe) {
        const auto& q = quads[e];
        if (q[4] != 4 || q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
        int r[4];
        if (s[edges[e][0]] > 0) { r[0] = q[0]; r[1] = q[1]; r[2] = q[3]; r[3] = q[2]; }
        else { r[0] = q[2]; r[1] = q[3]; r[2] = q[1]; r[3] = q[0]; }
        const int split[6] = { 0, 1, 3, 3, 1, 2 };
        for (int t : split) out.f.push_back(r[t]);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ hole fill

static std::vector<int> ear_clip(const Mesh& m, std::vector<int> idx) {
    std::vector<int> faces;
    std::vector<V3> p(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) p[i] = { m.v[idx[i] * 3], m.v[idx[i] * 3 + 1], m.v[idx[i] * 3 + 2] };
    while (true) {
        const size_t n = idx.size();
        if (n == 3) { faces.insert(faces.end(), { idx[2], idx[1], idx[0] }); break; }
        std::vector<V3> T(n);
        V3 center = { 0, 0, 0 };
        for (size_t i = 0; i < n; ++i) {
            const V3 d = sub(p[(i + 1) % n], p[i]);
            const double l = norm(d) + 1e-6;
            T[i] = { d[0] / l, d[1] / l, d[2] / l };
            for (int q = 0; q < 3; ++q) center[q] += p[i][q] / n;
        }
        size_t ear = 0;
        double best = -INFINITY;
        for (size_t i = 0; i < n; ++i) {
            const V3 tp = T[(i + n - 1) % n];
            const V3 N = cross({ -tp[0], -tp[1], -tp[2] }, T[i]);
            const V3 P = sub(p[(i + 1) % n], center), Q = sub(p[i], center);
            const double sg = dot(cross(P, Q), N);
            const double sin_v = norm(N) * (sg > 0 ? 1.0 : sg < 0 ? -1.0 : 0.0);
            const double A = std::atan2(sin_v, -dot(tp, T[i]));
            const double score = A == 0.0 ? INFINITY : 1.0 / A;
            if (score > best) { best = score; ear = i; }
        }
        const size_t i0 = (ear + 1) % n, i2 = (ear + n - 1) % n;
        faces.insert(faces.end(), { idx[i0], idx[ear], idx[i2] });
        idx.erase(idx.begin() + ear);
        p.erase(p.begin() + ear);
    }
    return faces;
}

void fill_holes(Mesh& m, int max_loop) {
    const size_t F = m.nf();
    std::unordered_map<uint64_t, int> count;
    auto und = [](int a, int b) { return key2(std::min(a, b), std::max(a, b)); };
    for (size_t t = 0; t < F; ++t)
        for (int e = 0; e < 3; ++e) count[und(m.f[t * 3 + e], m.f[t * 3 + (e + 1) % 3])]++;
    std::vector<std::array<int, 2>> bnd;                     // directed boundary edges, in upstream's order
    for (int e = 0; e < 3; ++e)
        for (size_t t = 0; t < F; ++t) {
            const int a = m.f[t * 3 + e], b = m.f[t * 3 + (e + 1) % 3];
            if (count[und(a, b)] == 1) bnd.push_back({ a, b });
        }
    std::unordered_map<int, std::vector<int>> outgoing;
    for (size_t i = 0; i < bnd.size(); ++i) outgoing[bnd[i][0]].push_back((int)i);
    std::vector<uint8_t> seen(bnd.size(), 0);
    std::vector<int> added;
    for (size_t i = 0; i < bnd.size(); ++i) {
        if (seen[i]) continue;
        seen[i] = 1;
        const int start = bnd[i][0];
        std::vector<int> loop = { start, bnd[i][1] };
        while (loop.back() != start) {
            bool moved = false;
            for (int nx : outgoing[loop.back()])
                if (!seen[nx]) { seen[nx] = 1; loop.push_back(bnd[nx][1]); moved = true; break; }
            if (!moved) break;
        }
        if (loop.front() == loop.back() && loop.size() > 3) {
            loop.pop_back();
            if ((int)loop.size() >= 3 && (int)loop.size() <= max_loop) {
                const std::vector<int> f = ear_clip(m, loop);
                added.insert(added.end(), f.begin(), f.end());
            }
        }
    }
    m.f.insert(m.f.end(), added.begin(), added.end());
}

// ------------------------------------------------------------------------------------------------ voxeliser

static constexpr double kHalf = 0.5;   // the unit voxel

static bool axis_overlaps(const V3 v[3], V3 a) {
    const double p0 = dot(v[0], a), p1 = dot(v[1], a), p2 = dot(v[2], a);
    const double r = kHalf * (std::fabs(a[0]) + std::fabs(a[1]) + std::fabs(a[2]));
    return std::min({ p0, p1, p2 }) <= r && std::max({ p0, p1, p2 }) >= -r;
}

static bool tri_box(const V3 v[3]) {                         // the unit voxel centred at the origin
    for (int k = 0; k < 3; ++k)
        if (std::min({ v[0][k], v[1][k], v[2][k] }) > kHalf || std::max({ v[0][k], v[1][k], v[2][k] }) < -kHalf) return false;
    const V3 e[3] = { sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2]) };
    for (const V3& ei : e)
        for (int k = 0; k < 3; ++k) {
            V3 u = { 0, 0, 0 };
            u[k] = 1;
            if (!axis_overlaps(v, cross(u, ei))) return false;
        }
    const V3 n = cross(e[0], e[1]);
    return std::fabs(dot(n, v[0])) <= kHalf * (std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2]));
}

static std::vector<std::array<int, 3>> voxelize(const Mesh& m, int res) {
    const double eps = 1e-6, pad = 3;
    V3 lo = { INFINITY, INFINITY, INFINITY }, hi = { -INFINITY, -INFINITY, -INFINITY };
    for (size_t i = 0; i < m.nv(); ++i)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], (double)m.v[i * 3 + k]); hi[k] = std::max(hi[k], (double)m.v[i * 3 + k]); }
    V3 center;
    double range = 0;
    for (int k = 0; k < 3; ++k) { lo[k] -= eps; hi[k] += eps; center[k] = (lo[k] + hi[k]) / 2; range = std::max(range, hi[k] - lo[k]); }
    const double scale = (res - pad * 2 - 2 * eps) / range;
    auto to_vox = [&](int vi) { V3 r; for (int k = 0; k < 3; ++k) r[k] = (m.v[vi * 3 + k] - center[k]) * scale + res / 2.0; return r; };
    std::unordered_set<uint64_t> seen;
    std::vector<std::array<int, 3>> out;
    for (size_t t = 0; t < m.nf(); ++t) {
        const V3 v[3] = { to_vox(m.f[t * 3]), to_vox(m.f[t * 3 + 1]), to_vox(m.f[t * 3 + 2]) };
        int a[3], b[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = std::max(0, (int)std::floor(std::min({ v[0][k], v[1][k], v[2][k] })));
            b[k] = std::min(res - 1, (int)std::floor(std::max({ v[0][k], v[1][k], v[2][k] })));
        }
        for (int x = a[0]; x <= b[0]; ++x)
            for (int y = a[1]; y <= b[1]; ++y)
                for (int z = a[2]; z <= b[2]; ++z) {
                    const V3 c = { x + 0.5, y + 0.5, z + 0.5 };
                    const V3 rel[3] = { sub(v[0], c), sub(v[1], c), sub(v[2], c) };
                    if (tri_box(rel) && seen.insert(key3(x, y, z)).second) out.push_back({ x, y, z });
                }
    }
    return out;
}

std::vector<std::array<int, 3>> adaptive_voxelize(const Mesh& m, int res, int budget, int* used) {
    double scale = 1.0;
    while (true) {
        const int cur = (int)(res * scale);
        if (cur < 7) throw std::runtime_error("adaptive_voxelize: the budget can't be met");
        std::vector<std::array<int, 3>> v = voxelize(m, cur);
        if ((int)v.size() <= budget) { if (used) *used = cur; return v; }
        scale *= 0.95;
    }
}

// ------------------------------------------------------------------------------------------------ clean-up

Mesh postprocess(const Mesh& in, int target, double ratio) {
    const Mesh kept = drop_small_components(in, ratio);
    return simplify_normalise(kept, target);
}

Mesh drop_small_components(const Mesh& in, double ratio) {
    const size_t F = in.nf();
    if (F == 0) throw std::runtime_error("postprocess: empty mesh");
    // connected face components over shared edges
    std::vector<int> parent(F);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int(int)> find = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    std::unordered_map<uint64_t, int> first;
    for (size_t t = 0; t < F; ++t)
        for (int e = 0; e < 3; ++e) {
            const int a = in.f[t * 3 + e], b = in.f[t * 3 + (e + 1) % 3];
            auto [it, fresh] = first.emplace(key2(std::min(a, b), std::max(a, b)), (int)t);
            if (!fresh) parent[find((int)t)] = find(it->second);
        }
    std::unordered_map<int, size_t> size;
    for (size_t t = 0; t < F; ++t) size[find((int)t)]++;
    int largest = -1;
    size_t best = 0;
    for (auto& [r, n] : size) if (n > best) { best = n; largest = r; }
    Mesh kept;
    std::unordered_map<int, int> remap;
    for (size_t t = 0; t < F; ++t) {
        const int r = find((int)t);
        if (r != largest && (double)size[r] / F < ratio) continue;
        for (int e = 0; e < 3; ++e) {
            const int v = in.f[t * 3 + e];
            auto [it, fresh] = remap.emplace(v, (int)kept.nv());
            if (fresh) kept.v.insert(kept.v.end(), { in.v[v * 3], in.v[v * 3 + 1], in.v[v * 3 + 2] });
            kept.f.push_back(it->second);
        }
    }
    return kept;
}

Mesh simplify_normalise(const Mesh& kept, int target) {
    Mesh out = kept;
    if ((int)kept.nf() > target) {
        namespace S = hi3d_fqms::Simplify;
        S::vertices.assign(kept.nv(), {});
        for (size_t i = 0; i < kept.nv(); ++i) { S::vertices[i].p.x = kept.v[i * 3]; S::vertices[i].p.y = kept.v[i * 3 + 1]; S::vertices[i].p.z = kept.v[i * 3 + 2]; }
        S::triangles.assign(kept.nf(), {});
        for (size_t t = 0; t < kept.nf(); ++t) {
            for (int e = 0; e < 3; ++e) S::triangles[t].v[e] = kept.f[t * 3 + e];
            S::triangles[t].attr = 0;
            S::triangles[t].material = -1;
        }
        S::simplify_mesh(target, 5.0, false);
        out.v.clear(); out.f.clear();
        for (auto& v : S::vertices) out.v.insert(out.v.end(), { (float)v.p.x, (float)v.p.y, (float)v.p.z });
        for (auto& t : S::triangles) if (!t.deleted) out.f.insert(out.f.end(), { t.v[0], t.v[1], t.v[2] });
        S::vertices.clear(); S::triangles.clear();
    }
    // centre on the vertex mean, radius 1
    V3 mean = { 0, 0, 0 };
    for (size_t i = 0; i < out.nv(); ++i) for (int k = 0; k < 3; ++k) mean[k] += out.v[i * 3 + k] / (double)out.nv();
    double r = 0;
    for (size_t i = 0; i < out.nv(); ++i) {
        double s2 = 0;
        for (int k = 0; k < 3; ++k) { const double d = out.v[i * 3 + k] - mean[k]; s2 += d * d; }
        r = std::max(r, std::sqrt(s2));
    }
    if (!(r > 0)) throw std::runtime_error("postprocess: zero radius");
    for (size_t i = 0; i < out.nv(); ++i) for (int k = 0; k < 3; ++k) out.v[i * 3 + k] = (float)((out.v[i * 3 + k] - mean[k]) / r);
    return out;
}

// ------------------------------------------------------------------------------------------------ OBJ

Mesh read_obj(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("can't read " + path);
    Mesh m;
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() < 2) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            float x, y, z; ss >> x >> y >> z;
            m.v.insert(m.v.end(), { x, y, z });
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::vector<int> poly;
            std::string tok;
            const int nv = (int)m.nv();
            while (ss >> tok) {
                const int i = std::stoi(tok.substr(0, tok.find('/')));
                const int idx = i < 0 ? nv + i : i - 1;
                if (idx < 0 || idx >= nv) throw std::runtime_error(path + ": OBJ face index out of range");
                poly.push_back(idx);
            }
            for (size_t k = 1; k + 1 < poly.size(); ++k) m.f.insert(m.f.end(), { poly[0], poly[k], poly[k + 1] });
        }
    }
    return m;
}

void write_obj(const Mesh& m, const std::string& path) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("can't write " + path);
    for (size_t i = 0; i < m.nv(); ++i) fprintf(f, "v %.6f %.6f %.6f\n", m.v[i * 3], m.v[i * 3 + 1], m.v[i * 3 + 2]);
    for (size_t t = 0; t < m.nf(); ++t) fprintf(f, "f %d %d %d\n", m.f[t * 3] + 1, m.f[t * 3 + 1] + 1, m.f[t * 3 + 2] + 1);
    fclose(f);
}

} // namespace hi3d

namespace hi3d {
Health health(const Mesh& m) {
    Health h;
    const size_t F = m.nf();
    std::unordered_map<uint64_t, int> cnt, first;
    std::vector<int> parent(F);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (size_t t = 0; t < F; ++t)
        for (int e = 0; e < 3; ++e) {
            const int a = m.f[t * 3 + e], b = m.f[t * 3 + (e + 1) % 3];
            const uint64_t k = key2(std::min(a, b), std::max(a, b));
            cnt[k]++;
            auto [it, fresh] = first.emplace(k, (int)t);
            if (!fresh) parent[find((int)t)] = find(it->second);
        }
    for (auto& [k, n] : cnt) { if (n == 1) h.open++; if (n > 2) h.nonmanifold++; }
    for (size_t t = 0; t < F; ++t) if (find((int)t) == (int)t) h.components++;
    return h;
}
} // namespace hi3d
