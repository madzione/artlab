// d3v3 engine: meshes (see d3v3_mesh.h). Apache-2.0.
#include "d3v3_mesh.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

// Fast Quadric Mesh Simplification (Sven Forstmann, MIT; pixal3d.cpp's thirdparty/fqms). Its functions are
// header-only and non-inline, and trellis_core already compiles them once, so they go into a namespace of our own.
#include <float.h>
#include <map>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
namespace d3v3_fqms {
#include "Simplify.h"
}
#undef loopi
#undef loopj
#undef loopk

namespace d3v3 {

// ------------------------------------------------------------------------------------------------ cases

static McCases make_cases() {
    McCases t;
    int eid[8][8];
    int n = 0;
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 8; ++k)
            if (!(k >> a & 1)) {
                t.edge[n] = { k, k | 1 << a };
                eid[k][k | 1 << a] = eid[k | 1 << a][k] = n;
                ++n;
            }
    // Faces as corner cycles, counter-clockwise seen from outside the cell.
    std::vector<std::array<int, 4>> faces;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        for (int s = 0; s < 2; ++s) {
            std::array<int, 4> f;
            const int ij[4][2] = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } };
            for (int i = 0; i < 4; ++i) f[i] = s << a | ij[i][0] << b | ij[i][1] << c;
            if (s == 0) std::reverse(f.begin(), f.end());
            faces.push_back(f);
        }
    }
    // the two faces each edge lies on
    std::vector<int> faces_of[12];
    for (int fi = 0; fi < (int)faces.size(); ++fi)
        for (int i = 0; i < 4; ++i) faces_of[eid[faces[fi][i]][faces[fi][(i + 1) % 4]]].push_back(fi);
    auto share_face = [&](int e1, int e2) {
        for (int a : faces_of[e1])
            for (int b : faces_of[e2])
                if (a == b) return true;
        return false;
    };
    for (int cs = 0; cs < 256; ++cs) {
        int next[12];
        std::fill(next, next + 12, -1);
        for (auto& f : faces) {
            bool in[4];
            for (int i = 0; i < 4; ++i) in[i] = cs >> f[i] & 1;
            for (int i = 0; i < 4; ++i) {
                if (!in[i] || in[(i + 3) % 4]) continue;          // i starts a run of inside corners
                int j = i;
                while (in[(j + 1) % 4] && (j + 1) % 4 != i) j = (j + 1) % 4;
                const int enter = eid[f[(i + 3) % 4]][f[i]], exit = eid[f[j]][f[(j + 1) % 4]];
                next[exit] = enter;
            }
        }
        bool seen[12] = {};
        for (int e = 0; e < 12; ++e) {
            if (next[e] < 0 || seen[e]) continue;
            std::vector<int> loop;
            for (int x = e; !seen[x]; x = next[x]) {
                seen[x] = true;
                loop.push_back(x);
                if (next[x] < 0) throw std::logic_error("mc: open loop");
            }
            const int li = (int)t.loops[cs].size();
            t.loops[cs].push_back(loop);
            auto& out = t.tris[cs];
            const size_t L = loop.size();
            if (L == 3) {
                out.push_back({ loop[0], loop[1], loop[2] });
            } else if (L == 4 && !share_face(loop[0], loop[2])) {
                out.push_back({ loop[0], loop[1], loop[2] });
                out.push_back({ loop[0], loop[2], loop[3] });
            } else if (L == 4 && !share_face(loop[1], loop[3])) {
                out.push_back({ loop[1], loop[2], loop[3] });
                out.push_back({ loop[1], loop[3], loop[0] });
            } else {
                for (size_t i = 0; i < L; ++i) out.push_back({ 12 + li, loop[i], loop[(i + 1) % L] });
            }
        }
    }
    // Orientation: with only corner 0 inside, the triangle must face away from it (towards +x+y+z).
    auto mid = [&](int e) {
        std::array<double, 3> p{};
        for (int c : { t.edge[e].first, t.edge[e].second })
            for (int a = 0; a < 3; ++a) p[a] += 0.5 * (c >> a & 1);
        return p;
    };
    const auto& tr = t.tris[1].at(0);
    const auto p0 = mid(tr[0]), p1 = mid(tr[1]), p2 = mid(tr[2]);
    const double u[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] }, v[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
    const double nx = u[1] * v[2] - u[2] * v[1], ny = u[2] * v[0] - u[0] * v[2], nz = u[0] * v[1] - u[1] * v[0];
    if (nx + ny + nz < 0)
        for (auto& list : t.tris)
            for (auto& tri : list) std::swap(tri[1], tri[2]);
    return t;
}

const McCases& mc_cases() {
    static const McCases t = make_cases();
    return t;
}

// ------------------------------------------------------------------------------------------------ extraction

// The triangles of one cell. `key[k]` identifies corner k's sample globally (edge vertices are shared through
// key·3 + axis); loop centres are the cell's own vertices.
static void emit_cell(const McCases& mc, int cs, int x, int y, int z, const int64_t key[8], const float val[8],
                      std::unordered_map<int64_t, int>& vid, Mesh& m) {
    int ev[12];
    std::fill(ev, ev + 12, -1);
    auto edge_vertex = [&](int e) {
        if (ev[e] >= 0) return ev[e];
        const auto [a, b] = mc.edge[e];
        const int axis = (a ^ b) == 1 ? 0 : (a ^ b) == 2 ? 1 : 2;
        auto [it, fresh] = vid.emplace(key[a] * 3 + axis, (int)m.nv());
        if (fresh) {
            const float s = val[a] / (val[a] - val[b]);
            float p[3] = { (float)(x + (a & 1)), (float)(y + (a >> 1 & 1)), (float)(z + (a >> 2 & 1)) };
            p[axis] += s;
            m.v.insert(m.v.end(), { p[0], p[1], p[2] });
        }
        return ev[e] = it->second;
    };
    int centre[4] = { -1, -1, -1, -1 };
    for (auto& tri : mc.tris[cs]) {
        int v3[3];
        for (int i = 0; i < 3; ++i) {
            const int id = tri[i];
            if (id < 12) { v3[i] = edge_vertex(id); continue; }
            int& cv = centre[id - 12];
            if (cv < 0) {
                float p[3] = { 0, 0, 0 };
                const auto& loop = mc.loops[cs][id - 12];
                for (int e : loop) {
                    const int vi = edge_vertex(e);
                    for (int a = 0; a < 3; ++a) p[a] += m.v[(size_t)vi * 3 + a] / (float)loop.size();
                }
                cv = (int)m.nv();
                m.v.insert(m.v.end(), { p[0], p[1], p[2] });
            }
            v3[i] = cv;
        }
        if (v3[0] != v3[1] && v3[1] != v3[2] && v3[0] != v3[2]) m.f.insert(m.f.end(), { v3[0], v3[1], v3[2] });
    }
}

Mesh marching_cubes_dense(const float* vol, int nx, int ny, int nz) {
    const McCases& mc = mc_cases();
    auto at = [&](int x, int y, int z) { return (int64_t)((int64_t)x * ny + y) * nz + z; };
    Mesh m;
    std::unordered_map<int64_t, int> vid;
    vid.reserve(1 << 22);
    for (int x = 0; x + 1 < nx; ++x)
        for (int y = 0; y + 1 < ny; ++y)
            for (int z = 0; z + 1 < nz; ++z) {
                int cs = 0;
                int64_t idx[8];
                for (int k = 0; k < 8; ++k) {
                    idx[k] = at(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2 & 1));
                    cs |= (vol[idx[k]] < 0.0f) << k;
                }
                if (cs == 0 || cs == 255) continue;
                float vals[8];
                for (int k = 0; k < 8; ++k) vals[k] = vol[idx[k]];
                emit_cell(mc, cs, x, y, z, idx, vals, vid, m);
            }
    return m;
}

Mesh marching_cubes_sparse(const std::vector<int64_t>& keys, const std::vector<float>& val, int64_t R) {
    const McCases& mc = mc_cases();
    auto find = [&](int64_t k) -> int64_t {
        auto it = std::lower_bound(keys.begin(), keys.end(), k);
        return (it != keys.end() && *it == k) ? it - keys.begin() : -1;
    };
    const int64_t off[8] = { 0, R * R, R, R * R + R, 1, R * R + 1, R + 1, R * R + R + 1 };   // corner k: x=k&1 ...
    Mesh m;
    std::unordered_map<int64_t, int> vid;
    vid.reserve(1 << 22);
    for (size_t s = 0; s < keys.size(); ++s) {
        const int64_t k0 = keys[s];
        const int64_t x = k0 / (R * R), y = k0 / R % R, z = k0 % R;
        if (x + 1 >= R || y + 1 >= R || z + 1 >= R) continue;
        int64_t idx[8];
        idx[0] = (int64_t)s;
        int cs = val[s] < 0.0f;
        bool ok = true;
        for (int k = 1; k < 8 && ok; ++k) {
            idx[k] = find(k0 + off[k]);
            ok = idx[k] >= 0;
            if (ok) cs |= (val[idx[k]] < 0.0f) << k;
        }
        if (!ok || cs == 0 || cs == 255) continue;
        int64_t kk[8];
        float vals[8];
        for (int k = 0; k < 8; ++k) { kk[k] = keys[idx[k]]; vals[k] = val[idx[k]]; }
        emit_cell(mc, cs, (int)x, (int)y, (int)z, kk, vals, vid, m);
    }
    return m;
}

// ------------------------------------------------------------------------------------------------ clean-up

Mesh simplify(const Mesh& in, int target) {
    if ((int)in.nf() <= target) return in;
    namespace S = d3v3_fqms::Simplify;
    S::vertices.assign(in.nv(), {});
    for (size_t i = 0; i < in.nv(); ++i) { S::vertices[i].p.x = in.v[i * 3]; S::vertices[i].p.y = in.v[i * 3 + 1]; S::vertices[i].p.z = in.v[i * 3 + 2]; }
    S::triangles.assign(in.nf(), {});
    for (size_t t = 0; t < in.nf(); ++t) {
        for (int e = 0; e < 3; ++e) S::triangles[t].v[e] = in.f[t * 3 + e];
        S::triangles[t].attr = 0;
        S::triangles[t].material = -1;
    }
    S::simplify_mesh(target, 5.0, false);
    Mesh out;
    for (auto& v : S::vertices) out.v.insert(out.v.end(), { (float)v.p.x, (float)v.p.y, (float)v.p.z });
    for (auto& t : S::triangles) if (!t.deleted) out.f.insert(out.f.end(), { t.v[0], t.v[1], t.v[2] });
    S::vertices.clear();
    S::triangles.clear();
    return out;
}

Mesh weld(const Mesh& in, float eps) {
    Mesh out;
    std::unordered_map<int64_t, int> at;
    std::vector<int> remap(in.nv());
    for (size_t i = 0; i < in.nv(); ++i) {
        int64_t q[3];
        for (int a = 0; a < 3; ++a) q[a] = (int64_t)std::llround(in.v[i * 3 + a] / eps) & 0x1FFFFF;
        const int64_t key = q[0] << 42 | q[1] << 21 | q[2];
        auto [it, fresh] = at.emplace(key, (int)out.nv());
        if (fresh) out.v.insert(out.v.end(), { in.v[i * 3], in.v[i * 3 + 1], in.v[i * 3 + 2] });
        remap[i] = it->second;
    }
    for (size_t t = 0; t < in.nf(); ++t) {
        const int a = remap[in.f[t * 3]], b = remap[in.f[t * 3 + 1]], c = remap[in.f[t * 3 + 2]];
        if (a != b && b != c && a != c) out.f.insert(out.f.end(), { a, b, c });
    }
    return out;
}

double signed_volume(const Mesh& m) {
    double vol = 0;
    for (size_t t = 0; t < m.nf(); ++t) {
        const float* a = &m.v[m.f[t * 3] * 3];
        const float* b = &m.v[m.f[t * 3 + 1] * 3];
        const float* c = &m.v[m.f[t * 3 + 2] * 3];
        vol += (double)a[0] * (b[1] * c[2] - b[2] * c[1]) - (double)a[1] * (b[0] * c[2] - b[2] * c[0]) +
               (double)a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    return vol / 6.0;
}

Health health(const Mesh& m) {
    Health h;
    const size_t F = m.nf();
    std::unordered_map<uint64_t, int> cnt, first;
    cnt.reserve(F * 2);
    first.reserve(F * 2);
    std::vector<int> parent(F);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (size_t t = 0; t < F; ++t)
        for (int e = 0; e < 3; ++e) {
            const int a = m.f[t * 3 + e], b = m.f[t * 3 + (e + 1) % 3];
            const uint64_t k = (uint64_t)std::min(a, b) << 32 | (uint32_t)std::max(a, b);
            cnt[k]++;
            auto [it, fresh] = first.emplace(k, (int)t);
            if (!fresh) parent[find((int)t)] = find(it->second);
        }
    for (auto& [k, n] : cnt) { if (n == 1) h.open++; if (n > 2) h.nonmanifold++; }
    for (size_t t = 0; t < F; ++t) if (find((int)t) == (int)t) h.components++;
    return h;
}

Mesh drop_small_parts(const Mesh& m, double ratio) {
    const size_t F = m.nf();
    if (F == 0 || ratio <= 0) return m;
    std::unordered_map<uint64_t, int> first;
    first.reserve(F * 2);
    std::vector<int> parent(F);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (size_t t = 0; t < F; ++t)
        for (int e = 0; e < 3; ++e) {
            const int a = m.f[t * 3 + e], b = m.f[t * 3 + (e + 1) % 3];
            const uint64_t k = (uint64_t)std::min(a, b) << 32 | (uint32_t)std::max(a, b);
            auto [it, fresh] = first.emplace(k, (int)t);
            if (!fresh) parent[find((int)t)] = find(it->second);
        }
    std::unordered_map<int, size_t> size;
    for (size_t t = 0; t < F; ++t) size[find((int)t)]++;
    int largest = -1;
    size_t best = 0;
    for (auto& [r, n] : size) if (n > best) { best = n; largest = r; }
    Mesh out;
    std::unordered_map<int, int> remap;
    for (size_t t = 0; t < F; ++t) {
        const int r = find((int)t);
        if (r != largest && (double)size[r] / F < ratio) continue;
        for (int e = 0; e < 3; ++e) {
            const int v = m.f[t * 3 + e];
            auto [it, fresh] = remap.emplace(v, (int)out.nv());
            if (fresh) out.v.insert(out.v.end(), { m.v[v * 3], m.v[v * 3 + 1], m.v[v * 3 + 2] });
            out.f.push_back(it->second);
        }
    }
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
            float x, y, z;
            ss >> x >> y >> z;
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
    for (size_t i = 0; i < m.nv(); ++i) fprintf(f, "v %.7g %.7g %.7g\n", m.v[i * 3], m.v[i * 3 + 1], m.v[i * 3 + 2]);
    for (size_t t = 0; t < m.nf(); ++t) fprintf(f, "f %d %d %d\n", m.f[t * 3] + 1, m.f[t * 3 + 1] + 1, m.f[t * 3 + 2] + 1);
    fclose(f);
}

// ------------------------------------------------------------------------------------------------ hole filling

namespace {

// fill_holes.py `_group_edges`: edges of all faces as [0,1] of every face, then [1,2], then [2,0]; per unique
// undirected edge its count and its first edge index.
struct EdgeGroups {
    std::vector<std::array<int, 2>> edges;
    std::vector<int64_t> keys;                 // sorted unique keys a·V + b (a < b)
    std::vector<int> counts;
    std::vector<int64_t> first;
};

EdgeGroups group_edges(const Mesh& m) {
    EdgeGroups g;
    const int64_t F = (int64_t)m.nf(), V = (int64_t)m.nv();
    g.edges.resize(3 * F);
    const int pr[3][2] = { { 0, 1 }, { 1, 2 }, { 2, 0 } };
    for (int s = 0; s < 3; ++s)
        for (int64_t t = 0; t < F; ++t) g.edges[s * F + t] = { m.f[t * 3 + pr[s][0]], m.f[t * 3 + pr[s][1]] };
    std::vector<std::pair<int64_t, int64_t>> ke(3 * F);
    for (int64_t e = 0; e < 3 * F; ++e) {
        const int64_t a = std::min(g.edges[e][0], g.edges[e][1]), b = std::max(g.edges[e][0], g.edges[e][1]);
        ke[e] = { a * V + b, e };
    }
    std::sort(ke.begin(), ke.end());
    for (size_t i = 0; i < ke.size();) {
        size_t j = i;
        while (j < ke.size() && ke[j].first == ke[i].first) ++j;
        g.keys.push_back(ke[i].first);
        g.counts.push_back((int)(j - i));
        g.first.push_back(ke[i].second);   // sorted by (key, e): the smallest edge index comes first
        i = j;
    }
    return g;
}

// fillhole.cpp build_boundary_loops1, verbatim in behaviour.
std::vector<std::vector<int32_t>> boundary_loops(const std::vector<std::array<int, 2>>& be) {
    std::map<int32_t, std::vector<int32_t>> edge_map;
    std::map<int32_t, int32_t> edge_stat;
    for (auto& e : be) {
        edge_map[e[0]].push_back(e[1]);
        edge_stat[e[0]] = 0;
        edge_stat[e[1]] = 0;
    }
    std::unordered_set<int32_t> visited;
    std::vector<std::vector<int32_t>> loops;
    for (auto it = edge_map.begin(); it != edge_map.end(); ++it) {
        const int32_t start = it->first;
        if (visited.count(start)) continue;
        std::vector<int32_t> loop;
        std::unordered_set<int32_t> temp;
        int32_t curr = start, prev = -1, next_v = -1;
        visited.insert(curr);
        loop.push_back(curr);
        temp.insert(curr);
        while (true) {
            const auto& nb = edge_map[curr];   // may insert an empty entry, as upstream's operator[] does
            if (nb.empty()) break;
            next_v = (nb.size() == 1 || prev == -1) ? nb[0] : nb[edge_stat[curr] % 2];
            if (next_v == -1 || temp.count(next_v)) break;
            loop.push_back(next_v);
            temp.insert(next_v);
            prev = curr;
            curr = next_v;
        }
        if (next_v != loop[0]) {
            edge_stat[next_v] = edge_stat[next_v] + 1;
            continue;
        }
        if (loop.size() >= 3) {
            for (int32_t v : loop) {
                edge_stat[v] = edge_stat[v] + 1;
                visited.insert(v);
            }
            loops.push_back(loop);
        }
    }
    return loops;
}

struct F3 { float x, y, z; };

float turn_angle(F3 p, F3 c, F3 n, F3 nrm) {
    const F3 v1 = { c.x - p.x, c.y - p.y, c.z - p.z }, v2 = { n.x - c.x, n.y - c.y, n.z - c.z };
    const float l1 = std::sqrt(v1.x * v1.x + v1.y * v1.y + v1.z * v1.z) + 1e-8f;
    const float l2 = std::sqrt(v2.x * v2.x + v2.y * v2.y + v2.z * v2.z) + 1e-8f;
    float d = -(v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (l1 * l2);
    d = std::max(-1.0f, std::min(1.0f, d));
    float th = std::acos(d);
    const F3 cr = { v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z, v1.x * v2.y - v1.y * v2.x };
    if (cr.x * nrm.x + cr.y * nrm.y + cr.z * nrm.z < 0.0f) th = 2.0f * (float)M_PI - th;
    return th;
}

} // namespace

size_t fill_holes(Mesh& m, double max_edge) {
    if (m.f.empty()) return 0;
    const int64_t V = (int64_t)m.nv();
    EdgeGroups g = group_edges(m);
    {
        const int64_t F = (int64_t)m.nf();
        std::vector<int> open(F, 0);
        std::vector<char> keep(F, 1);
        for (size_t u = 0; u < g.keys.size(); ++u) {
            if (g.counts[u] == 1) ++open[g.first[u] % F];
            if (g.counts[u] > 2) keep[g.first[u] % F] = 0;
        }
        bool all = true;
        for (int64_t t = 0; t < F; ++t) {
            if (open[t] == 2) keep[t] = 0;
            all &= keep[t] != 0;
        }
        if (!all) {
            std::vector<int> f;
            f.reserve(m.f.size());
            for (int64_t t = 0; t < F; ++t)
                if (keep[t]) f.insert(f.end(), m.f.begin() + t * 3, m.f.begin() + t * 3 + 3);
            m.f.swap(f);
            if (m.f.empty()) return 0;
            g = group_edges(m);
        }
    }
    const int64_t F = (int64_t)m.nf();
    std::vector<int> open(F, 0);
    for (size_t u = 0; u < g.keys.size(); ++u)
        if (g.counts[u] == 1) ++open[g.first[u] % F];
    std::vector<std::array<int, 2>> be;
    for (size_t u = 0; u < g.keys.size(); ++u)
        if (g.counts[u] == 1 && open[g.first[u] % F] < 3) {
            const auto& e = g.edges[g.first[u]];
            be.push_back({ e[1], e[0] });
        }
    if (be.empty()) return 0;
    std::vector<std::vector<int32_t>> loops = boundary_loops(be);
    // edges_keys: the unique edges of the faces, as (a << 32) | b
    std::vector<int64_t> ek(g.keys.size());
    for (size_t u = 0; u < g.keys.size(); ++u) ek[u] = ((g.keys[u] / V) << 32) | (g.keys[u] % V);
    std::sort(ek.begin(), ek.end());
    auto exists = [&](int32_t a, int32_t b) {
        const int64_t k = ((int64_t)std::min(a, b) << 32) | std::max(a, b);
        return std::binary_search(ek.begin(), ek.end(), k);
    };
    auto P = [&](int32_t i) { return F3{ m.v[(size_t)i * 3], m.v[(size_t)i * 3 + 1], m.v[(size_t)i * 3 + 2] }; };
    const double lim2 = max_edge * max_edge;
    const bool limited = std::isfinite(lim2);
    auto within = [&](int32_t a, int32_t b) {
        const F3 p = P(a), q = P(b);
        const double dx = (double)p.x - q.x, dy = (double)p.y - q.y, dz = (double)p.z - q.z;
        return dx * dx + dy * dy + dz * dz <= lim2;
    };
    size_t added = 0, kept = 0;
    for (auto loop : loops) {
        const int L = (int)loop.size();
        bool ok = true;
        if (limited)
            for (int i = 0; i < L && ok; ++i) ok = within(loop[i], loop[(i + 1) % L]);
        if (!ok) continue;
        F3 nrm = { 0, 0, 0 };
        for (int i = 0; i < L; ++i) {
            const F3 a = P(loop[i]), b = P(loop[(i + 1) % L]);
            nrm.x += a.y * b.z - a.z * b.y;
            nrm.y += a.z * b.x - a.x * b.z;
            nrm.z += a.x * b.y - a.y * b.x;
        }
        const float nl = std::sqrt(nrm.x * nrm.x + nrm.y * nrm.y + nrm.z * nrm.z) + 1e-12f;
        nrm = { nrm.x / nl, nrm.y / nl, nrm.z / nl };
        std::vector<int> tris;
        int remain = L;
        while (remain > 2 && ok) {
            float best = 1e9f;
            int bi = -1;
            for (int i = 0; i < remain; ++i) {
                const int32_t ip = loop[(i - 1 + remain) % remain], ic = loop[i], in = loop[(i + 1) % remain];
                if (limited && !within(ip, in)) continue;
                float a = turn_angle(P(ip), P(ic), P(in), nrm);
                if (exists(ip, in)) a += 10.0f;
                if (a < best) { best = a; bi = i; }
            }
            if (bi < 0) { ok = false; break; }
            tris.push_back(loop[(bi - 1 + remain) % remain]);
            tris.push_back(loop[bi]);
            tris.push_back(loop[(bi + 1) % remain]);
            loop.erase(loop.begin() + bi);
            --remain;
        }
        if (!ok) continue;
        m.f.insert(m.f.end(), tris.begin(), tris.end());
        added += tris.size() / 3;
        ++kept;
    }
    printf("      [d3v3] hole filling at max edge %.2f: %zu of %zu loops, %zu faces\n", max_edge, kept, loops.size(), added);
    return added;
}

// ------------------------------------------------------------------------------------------------ voxeliser

namespace {

bool axis_overlaps(const F3 v[3], F3 a, float h) {
    if (a.x == 0 && a.y == 0 && a.z == 0) return true;
    const float p0 = v[0].x * a.x + v[0].y * a.y + v[0].z * a.z;
    const float p1 = v[1].x * a.x + v[1].y * a.y + v[1].z * a.z;
    const float p2 = v[2].x * a.x + v[2].y * a.y + v[2].z * a.z;
    const float r = h * (std::fabs(a.x) + std::fabs(a.y) + std::fabs(a.z));
    return !(std::min(p0, std::min(p1, p2)) > r || std::max(p0, std::max(p1, p2)) < -r);
}

// cudavoxelize triangleIntersectsCube: v relative to the cube's centre, half size h.
bool tri_cube(const F3 v[3], float h) {
    const F3 e0 = { v[1].x - v[0].x, v[1].y - v[0].y, v[1].z - v[0].z };
    const F3 e1 = { v[2].x - v[1].x, v[2].y - v[1].y, v[2].z - v[1].z };
    const F3 e2 = { v[0].x - v[2].x, v[0].y - v[2].y, v[0].z - v[2].z };
    const F3 axes[13] = {
        { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 },
        { e0.y * e1.z - e0.z * e1.y, e0.z * e1.x - e0.x * e1.z, e0.x * e1.y - e0.y * e1.x },
        { 0, -e0.z, e0.y }, { 0, -e1.z, e1.y }, { 0, -e2.z, e2.y },
        { e0.z, 0, -e0.x }, { e1.z, 0, -e1.x }, { e2.z, 0, -e2.x },
        { -e0.y, e0.x, 0 }, { -e1.y, e1.x, 0 }, { -e2.y, e2.x, 0 },
    };
    for (const F3& a : axes)
        if (!axis_overlaps(v, a, h)) return false;
    return true;
}

} // namespace

std::vector<std::array<int, 3>> mesh_patches(const Mesh& m, int res, int patch, size_t max_tokens, float* scale_out) {
    if (m.nf() == 0) throw std::runtime_error("mesh_patches: the coarse mesh has no faces");
    float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX }, hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    for (size_t i = 0; i < m.nv(); ++i)
        for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], m.v[i * 3 + a]); hi[a] = std::max(hi[a], m.v[i * 3 + a]); }
    const float extent = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2]));
    if (!(extent > 0)) throw std::runtime_error("mesh_patches: the coarse mesh has zero extent");
    std::vector<float> c(m.v.size());
    for (size_t i = 0; i < m.nv(); ++i)
        for (int a = 0; a < 3; ++a) c[i * 3 + a] = (m.v[i * 3 + a] - (lo[a] + hi[a]) / 2) * (1.9f / extent);
    const int D = res, G = res / patch;
    const float pitch = 1.0f / (D - 1), h = 0.5f * pitch;
    float scale = 1.0f;
    while (true) {
        // A touched voxel marks its patch and the patch of its +1 neighbour on each axis (no dense voxel grid: at
        // 1536³ it would be 3.6 GB); a voxel whose eight patches are all marked already needs no test.
        std::vector<uint8_t> occ((size_t)G * G * G, 0);
        auto pidx = [&](int i, int j, int k, int s) {
            const int x = (s & 1 ? std::min(i + 1, D - 1) : i) / patch, y = (s & 2 ? std::min(j + 1, D - 1) : j) / patch;
            const int z = (s & 4 ? std::min(k + 1, D - 1) : k) / patch;
            return ((size_t)x * G + y) * G + z;
        };
        for (size_t t = 0; t < m.nf(); ++t) {
            F3 tv[3];
            for (int q = 0; q < 3; ++q) {
                const int vi = m.f[t * 3 + q];
                tv[q] = { c[vi * 3] * scale * 0.5f, c[vi * 3 + 1] * scale * 0.5f, c[vi * 3 + 2] * scale * 0.5f };
            }
            int mn[3], mx[3];
            for (int a = 0; a < 3; ++a) {
                float l = FLT_MAX, u = -FLT_MAX;
                for (int q = 0; q < 3; ++q) { l = std::min(l, (&tv[q].x)[a]); u = std::max(u, (&tv[q].x)[a]); }
                mn[a] = std::max(0, (int)std::floor((l + 0.5f) * (D - 1)) - 1);
                mx[a] = std::min(D - 1, (int)std::floor((u + 0.5f) * (D - 1)) + 1);
            }
            for (int i = mn[0]; i <= mx[0]; ++i)
                for (int j = mn[1]; j <= mx[1]; ++j)
                    for (int k = mn[2]; k <= mx[2]; ++k) {
                        bool all = true;
                        for (int s = 0; s < 8 && all; ++s) all = occ[pidx(i, j, k, s)] != 0;
                        if (all) continue;
                        const F3 cc = { i * pitch - 0.5f + h, j * pitch - 0.5f + h, k * pitch - 0.5f + h };
                        F3 rel[3];
                        for (int q = 0; q < 3; ++q) rel[q] = { tv[q].x - cc.x, tv[q].y - cc.y, tv[q].z - cc.z };
                        if (tri_cube(rel, h))
                            for (int s = 0; s < 8; ++s) occ[pidx(i, j, k, s)] = 1;
                    }
        }
        std::vector<std::array<int, 3>> coords;
        for (int x = 0; x < G; ++x)
            for (int y = 0; y < G; ++y)
                for (int z = 0; z < G; ++z)
                    if (occ[((size_t)x * G + y) * G + z]) coords.push_back({ x, y, z });
        if (coords.empty()) throw std::runtime_error("mesh_patches: no occupied patches");
        if (coords.size() <= max_tokens) {
            if (scale_out) *scale_out = scale;
            return coords;
        }
        if (scale < 1.0f / (res - 1)) throw std::runtime_error("mesh_patches: too many tokens at any scale");
        scale *= 0.99f;
    }
}

Mesh sparse_sdf_mesh(const std::vector<float>& sdf, const std::vector<std::array<int, 3>>& coords, int res, int patch,
                     float threshold) {
    const int P3 = patch * patch * patch;
    const int64_t R = res;
    std::vector<std::pair<int64_t, float>> kv;
    kv.reserve(sdf.size());
    for (size_t p = 0; p < coords.size(); ++p)
        for (int i = 0; i < P3; ++i) {
            const int x = coords[p][0] * patch + i / (patch * patch), y = coords[p][1] * patch + i / patch % patch;
            const int z = coords[p][2] * patch + i % patch;
            if (x >= res - 1 || y >= res - 1 || z >= res - 1) continue;
            kv.push_back({ ((int64_t)x * R + y) * R + z, sdf[p * P3 + i] - threshold });
        }
    std::sort(kv.begin(), kv.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<int64_t> keys(kv.size());
    std::vector<float> val(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) { keys[i] = kv[i].first; val[i] = kv[i].second; }
    kv.clear();
    kv.shrink_to_fit();
    Mesh m = marching_cubes_sparse(keys, val, R);
    const float s = 1.0f / (res - 1);
    for (float& v : m.v) v = v * s - 0.5f;
    return m;
}

} // namespace d3v3
