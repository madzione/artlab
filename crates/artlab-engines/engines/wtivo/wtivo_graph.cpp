// SPDX-License-Identifier: Apache-2.0
// CelloCut's graph cut over Delaunay tetrahedra, as WTiVo builds it (native/gpupr/wtivo_gpupr_bindings.cpp @ 7a0ac7c,
// Apache-2.0): shell tets (label 0) are fixed to the source, label-1 tets on the convex hull to the sink, the rest are
// graph nodes with one net terminal capacity each ("reduced graph"). WTiVo solves it with a CUDA push-relabel; here
// it is solved on the CPU with our own Boykov–Kolmogorov max-flow (docs/watertight.md#the-program). The cut surface extraction follows
// WTiVo's surface_extraction_topology_cuda (faces of inside tets towards the rest, wound away from the tet).

#include "wtivo.h"
#include "wtivo_vk.h"

#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <stdexcept>

namespace wtivo {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr int FACE[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
constexpr int OPP[4] = {3, 2, 1, 0};
// Capacities above this are clamped (a face that big is never worth cutting) so residuals fit an int32.
constexpr int64_t CAP_MAX = 1LL << 28;  // four of them still fit an int32 terminal

// Boykov–Kolmogorov max-flow (PAMI 2004) on a graph where every node has at most four arcs (the tet's faces).
// Arc a = node·4 + slot; sis[a] is the reverse arc. tr[i] > 0: residual from the source, < 0: residual to the sink.
struct BK {
    static constexpr int32_t NONE = -1, TERMINAL = -2, ORPHAN = -3;
    static constexpr int32_t INF_D = std::numeric_limits<int32_t>::max();
    size_t n;
    std::vector<int32_t> head, rc, sis;
    std::vector<int64_t> tr;
    std::vector<int32_t> parent, ts, dist;
    std::vector<uint8_t> sink, queued;
    std::deque<int32_t> active, orphans;
    int32_t time = 0;
    int64_t flow = 0;

    explicit BK(size_t nodes) : n(nodes), head(4 * nodes, -1), rc(4 * nodes, 0), sis(4 * nodes, -1), tr(nodes, 0) {}

    void activate(int32_t i) {
        if (!queued[i]) { queued[i] = 1; active.push_back(i); }
    }

    void init() {
        parent.assign(n, NONE);
        ts.assign(n, 0);
        dist.assign(n, 0);
        sink.assign(n, 0);
        queued.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (tr[i] != 0) {
                sink[i] = tr[i] < 0;
                parent[i] = TERMINAL;
                dist[i] = 1;
                activate((int32_t)i);
            }
        }
    }

    // Distance to the tree's terminal through j, or INF_D when j's path ends at an orphan (marks the path).
    int32_t origin(int32_t j) {
        int32_t d = 0;
        int32_t y = j;
        while (true) {
            if (ts[y] == time) { d += dist[y]; break; }
            const int32_t a = parent[y];
            ++d;
            if (a == TERMINAL) { ts[y] = time; dist[y] = 1; break; }
            if (a == ORPHAN || a == NONE) return INF_D;
            y = head[a];
        }
        for (y = j; ts[y] != time; y = head[parent[y]]) { ts[y] = time; dist[y] = d--; }
        return dist[j];
    }

    void adopt(int32_t x) {
        const bool s = sink[x];
        int32_t best = NONE, dmin = INF_D;
        for (int k = 0; k < 4; ++k) {
            const int32_t a = 4 * x + k, j = head[a];
            if (j < 0 || sink[j] != s || parent[j] == NONE) continue;
            // source tree: flow j → x needs residual on j→x (sis[a]); sink tree: x → j needs residual on a
            if ((s ? rc[a] : rc[sis[a]]) <= 0) continue;
            const int32_t d = origin(j);
            if (d < dmin) { dmin = d; best = a; }
        }
        if (best != NONE) {
            parent[x] = best;
            ts[x] = time;
            dist[x] = dmin + 1;
            return;
        }
        for (int k = 0; k < 4; ++k) {
            const int32_t a = 4 * x + k, j = head[a];
            if (j < 0 || sink[j] != s || parent[j] == NONE) continue;
            if ((s ? rc[a] : rc[sis[a]]) > 0) activate(j);
            const int32_t pj = parent[j];
            if (pj >= 0 && head[pj] == x) { parent[j] = ORPHAN; orphans.push_back(j); }
        }
        parent[x] = NONE;
    }

    // Push the bottleneck along source → u →(a)→ v → sink.
    void augment(int32_t a) {
        const int32_t u = a / 4, v = head[a];
        int64_t b = rc[a];
        for (int32_t x = u; parent[x] != TERMINAL; x = head[parent[x]]) b = std::min<int64_t>(b, rc[sis[parent[x]]]);
        { int32_t x = u; while (parent[x] != TERMINAL) x = head[parent[x]]; b = std::min(b, tr[x]); }
        for (int32_t x = v; parent[x] != TERMINAL; x = head[parent[x]]) b = std::min<int64_t>(b, rc[parent[x]]);
        { int32_t x = v; while (parent[x] != TERMINAL) x = head[parent[x]]; b = std::min(b, -tr[x]); }
        rc[a] -= (int32_t)b;
        rc[sis[a]] += (int32_t)b;
        for (int32_t x = u;;) {
            const int32_t p = parent[x];
            if (p == TERMINAL) {
                tr[x] -= b;
                if (tr[x] == 0) { parent[x] = ORPHAN; orphans.push_back(x); }
                break;
            }
            const int32_t up = head[p];
            rc[sis[p]] -= (int32_t)b;
            rc[p] += (int32_t)b;
            if (rc[sis[p]] == 0) { parent[x] = ORPHAN; orphans.push_back(x); }
            x = up;
        }
        for (int32_t x = v;;) {
            const int32_t p = parent[x];
            if (p == TERMINAL) {
                tr[x] += b;
                if (tr[x] == 0) { parent[x] = ORPHAN; orphans.push_back(x); }
                break;
            }
            const int32_t up = head[p];
            rc[p] -= (int32_t)b;
            rc[sis[p]] += (int32_t)b;
            if (rc[p] == 0) { parent[x] = ORPHAN; orphans.push_back(x); }
            x = up;
        }
        flow += b;
    }

    void solve() {
        init();
        while (!active.empty()) {
            const int32_t i = active.front();
            active.pop_front();
            queued[i] = 0;
            if (parent[i] == NONE) continue;
            int32_t meet = NONE;  // an arc from a source-tree node to a sink-tree node
            for (int k = 0; k < 4 && meet == NONE; ++k) {
                const int32_t a = 4 * i + k, j = head[a];
                if (j < 0) continue;
                if (!sink[i]) {
                    if (rc[a] <= 0) continue;
                    if (parent[j] == NONE) {
                        sink[j] = 0; parent[j] = sis[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; activate(j);
                    } else if (sink[j]) {
                        meet = a;
                    } else if (ts[j] <= ts[i] && dist[j] > dist[i]) {
                        parent[j] = sis[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1;
                    }
                } else {
                    if (rc[sis[a]] <= 0) continue;
                    if (parent[j] == NONE) {
                        sink[j] = 1; parent[j] = sis[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1; activate(j);
                    } else if (!sink[j]) {
                        meet = sis[a];
                    } else if (ts[j] <= ts[i] && dist[j] > dist[i]) {
                        parent[j] = sis[a]; ts[j] = ts[i]; dist[j] = dist[i] + 1;
                    }
                }
            }
            if (meet == NONE) continue;
            ++time;
            augment(meet);
            while (!orphans.empty()) {
                const int32_t x = orphans.front();
                orphans.pop_front();
                adopt(x);
            }
            if (parent[i] != NONE) activate(i);  // i may still have paths left
        }
    }

    // 1 = the sink side (outside); nodes in neither tree can't reach the sink and stay inside, as in WTiVo.
    bool outside(size_t i) const { return parent[i] != NONE && sink[i]; }
};

int64_t face_capacity(const std::vector<double>& V, const int32_t* t, int fi, bool same, double fill, double scale) {
    const double* p0 = &V[3 * (size_t)t[FACE[fi][0]]];
    const double* p1 = &V[3 * (size_t)t[FACE[fi][1]]];
    const double* p2 = &V[3 * (size_t)t[FACE[fi][2]]];
    const double x1 = p1[0] - p0[0], y1 = p1[1] - p0[1], z1 = p1[2] - p0[2];
    const double x2 = p2[0] - p0[0], y2 = p2[1] - p0[1], z2 = p2[2] - p0[2];
    const double cx = y1 * z2 - z1 * y2, cy = z1 * x2 - x1 * z2, cz = x1 * y2 - y1 * x2;
    const double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
    const double pen = area * scale * (same ? 1.0 + fill : 1.0);
    return std::min<int64_t>((int64_t)pen, CAP_MAX);
}

}  // namespace

void graph_cut(const std::vector<double>& V, const std::vector<int32_t>& T, const std::vector<int32_t>& N,
               std::vector<uint8_t>& labels, double fill, double scale, int threads, const std::string& solver, CutStats& st) {
    const auto t0 = Clock::now();
    const size_t nt = T.size() / 4;
    tbb::global_control ctl(tbb::global_control::max_allowed_parallelism, (size_t)std::max(1, threads));
    // −2 fixed source (shell), −3 fixed sink (outside, on the hull), else the free node's id.
    std::vector<int32_t> id(nt);
    size_t free_n = 0;
    for (size_t i = 0; i < nt; ++i) {
        bool hull = false;
        for (int k = 0; k < 4; ++k) hull |= N[4*i + k] < 0;
        if (labels[i] == 0) { id[i] = -2; ++st.fixed_source; }
        else if (hull) { id[i] = -3; ++st.fixed_sink; }
        else id[i] = (int32_t)free_n++;
    }
    st.free_nodes = free_n;
    if (free_n > (size_t)std::numeric_limits<int32_t>::max() / 4) throw std::runtime_error("graph_cut: too many free tets");
    std::vector<uint32_t> old(free_n);
    for (size_t i = 0; i < nt; ++i) if (id[i] >= 0) old[(size_t)id[i]] = (uint32_t)i;

    BK g(free_n);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, free_n, 1 << 15), [&](const auto& r) {
        for (size_t q = r.begin(); q != r.end(); ++q) {
            const size_t i = old[q];
            int64_t src = 0, snk = 0;
            for (int k = 0; k < 4; ++k) {
                const int32_t j = N[4*i + k];  // free tets never touch the hull
                const int64_t cap = face_capacity(V, &T[4*i], k, labels[i] == labels[(size_t)j], fill, scale);
                const int32_t m = id[(size_t)j];
                if (m >= 0) { g.head[4*q + k] = m; g.rc[4*q + k] = (int32_t)cap; }
                else if (m == -2) src += cap;
                else snk += cap;
            }
            g.tr[q] = src - snk;  // min(src, snk) flows straight through: a constant of the cut
        }
    });
    // Reverse arcs: neighbour m's slot that points back at q.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, free_n, 1 << 15), [&](const auto& r) {
        for (size_t q = r.begin(); q != r.end(); ++q)
            for (int k = 0; k < 4; ++k) {
                const int32_t m = g.head[4*q + k];
                if (m < 0) continue;
                for (int s = 0; s < 4; ++s)
                    if (g.head[4*(size_t)m + s] == (int32_t)q) { g.sis[4*q + k] = 4 * m + s; break; }
                if (g.sis[4*q + k] < 0) throw std::runtime_error("graph_cut: neighbour without the reverse face");
            }
    });
    for (size_t a = 0; a < 4 * free_n; ++a) st.free_edges += g.head[a] >= 0;
    st.free_edges /= 2;
    st.build_s = since(t0);

    std::vector<uint8_t> out_vk;
    int64_t flow_vk = -1;
    if (solver != "cpu") {
        std::vector<uint32_t> res(g.rc.begin(), g.rc.end());
        std::vector<int32_t> term(g.tr.begin(), g.tr.end());
        VkSolveStats vs;
        if (vk_push_relabel((uint32_t)free_n, g.head, res, term, out_vk, flow_vk, vs)) {
            st.solver = "push-relabel on " + vs.device + ", " + std::to_string(vs.rounds) + " rounds, " +
                        std::to_string(vs.global_relabels) + " relabels, upload " + std::to_string(vs.upload_s).substr(0, 4) + "s";
            st.solve_s = vs.solve_s;
            st.flow = flow_vk;
        } else if (solver == "vulkan") {
            throw std::runtime_error("graph_cut: no Vulkan device with 64-bit atomics");
        } else {
            std::printf("[wtivo] no usable Vulkan device; solving on the CPU\n");
        }
    }
    if (solver == "check" || out_vk.empty()) {
        const auto t1 = Clock::now();
        g.solve();
        const double s = since(t1);
        if (out_vk.empty()) { st.solve_s = s; st.flow = g.flow; st.solver = "bk-cpu"; }
        else {
            size_t diff = 0;
            for (size_t q = 0; q < free_n; ++q) diff += out_vk[q] != (g.outside(q) ? 1 : 0);
            std::printf("[wtivo] check: CPU %.1fs flow %lld, GPU flow %lld, %zu of %zu labels differ\n", s, (long long)g.flow,
                        (long long)flow_vk, diff, free_n);
        }
    }
    for (size_t q = 0; q < free_n; ++q) labels[old[q]] = out_vk.empty() ? (g.outside(q) ? 1 : 0) : out_vk[q];
}

Mesh cut_surface(const std::vector<double>& V, const std::vector<int32_t>& T, const std::vector<int32_t>& N,
                 const std::vector<uint8_t>& L) {
    const size_t nt = T.size() / 4;
    std::vector<int32_t> raw;
    for (size_t i = 0; i < nt; ++i) {
        if (L[i] != 0) continue;
        const int32_t* t = &T[4*i];
        for (int fi = 0; fi < 4; ++fi) {
            const int32_t j = N[4*i + fi];
            if (j >= 0 && L[(size_t)j] == 0) continue;
            int a = t[FACE[fi][0]], b = t[FACE[fi][1]], c = t[FACE[fi][2]];
            const int fourth = t[OPP[fi]];
            if (a > b) std::swap(a, b);
            if (b > c) std::swap(b, c);
            if (a > b) std::swap(a, b);
            const double *v0 = &V[3*(size_t)a], *v1 = &V[3*(size_t)b], *v2 = &V[3*(size_t)c], *vp = &V[3*(size_t)fourth];
            const double x1 = v1[0] - v0[0], y1 = v1[1] - v0[1], z1 = v1[2] - v0[2];
            const double x2 = v2[0] - v0[0], y2 = v2[1] - v0[1], z2 = v2[2] - v0[2];
            const double cx = y1 * z2 - z1 * y2, cy = z1 * x2 - x1 * z2, cz = x1 * y2 - y1 * x2;
            const double vol = cx * (vp[0] - v0[0]) + cy * (vp[1] - v0[1]) + cz * (vp[2] - v0[2]);
            raw.push_back(a);
            raw.push_back(vol < 0.0 ? b : c);
            raw.push_back(vol < 0.0 ? c : b);
        }
    }
    Mesh out;
    std::vector<int32_t> remap(V.size() / 3, -1);
    out.f.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        int32_t& r = remap[(size_t)raw[i]];
        if (r < 0) {
            r = (int32_t)out.V();
            for (int d = 0; d < 3; ++d) out.v.push_back((float)V[3*(size_t)raw[i] + d]);
        }
        out.f[i] = r;
    }
    return out;
}

}  // namespace wtivo
