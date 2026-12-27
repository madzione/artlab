// hi3d.cpp — Hi3D's sparse mesh decoder (see hi3d_decoder.h).
#include "hi3d_decoder.h"

#include "parallel_for.h"
#include "sparse.h"
#include "trellis_model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace hi3d {
using T = ggml_tensor;
using trellis::Model;

uint64_t zorder(int x, int y, int z) {
    uint64_t k = 0;
    for (int i = 0; i < 16; ++i) {
        k |= (uint64_t)((x >> i) & 1) << (3 * i + 2);
        k |= (uint64_t)((y >> i) & 1) << (3 * i + 1);
        k |= (uint64_t)((z >> i) & 1) << (3 * i);
    }
    return k;
}

namespace {

constexpr int kSkipPoints = 12000000;   // SparseResnetBlock passes inputs above this through (upstream guard)
constexpr int kPatch = 48;              // serialized attention window
constexpr int64_t kChunk = 1 << 20;     // points per conv / statistics chunk (also under Vulkan's ~2 M-row matmul limit)

struct Graph {
    ggml_context* c = nullptr;
    std::vector<std::pair<T*, const void*>> inputs;
    std::vector<T*> outputs;
    std::vector<T*> effects;                                // computed (e.g. copies into persistent tensors), not read back
    explicit Graph() {
        const size_t meta = ggml_tensor_overhead() * 65536 + ggml_graph_overhead_custom(65536, false) + (1 << 20);
        c = ggml_init({ meta, nullptr, true });
    }
    ~Graph() { ggml_free(c); }
    T* input(ggml_type t, int64_t n0, int64_t n1, const void* data) {
        T* x = n1 > 0 ? ggml_new_tensor_2d(c, t, n0, n1) : ggml_new_tensor_1d(c, t, n0);
        ggml_set_input(x);
        inputs.push_back({ x, data });
        return x;
    }
    // Computes every output on the model's backend and returns them as floats.
    std::vector<std::vector<float>> run(const Model& m) {
        ggml_cgraph* g = ggml_new_graph_custom(c, 65536, false);
        for (T* o : outputs) { ggml_set_output(o); ggml_build_forward_expand(g, o); }
        for (T* e : effects) ggml_build_forward_expand(g, e);
        trellis::check_graph_supported(m.backend, g, "hi3d-decoder");
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
        if (!ggml_gallocr_alloc_graph(alloc, g)) throw std::runtime_error("hi3d decoder: graph allocation failed");
        if (getenv("HI3D_DEBUG") && atoi(getenv("HI3D_DEBUG")) >= 2) printf("[hi3d] debug: decoder graph %d nodes, activations %.2f GB\n", ggml_graph_n_nodes(g), ggml_gallocr_get_buffer_size(alloc, 0) / 1e9);
        for (auto& [t, d] : inputs) if (t->buffer) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));   // unused inputs stay unallocated
        if (ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("hi3d decoder: compute failed");
        std::vector<std::vector<float>> res;
        for (T* o : outputs) {
            res.emplace_back(ggml_nelements(o));
            ggml_backend_tensor_get(o, res.back().data(), 0, res.back().size() * sizeof(float));
        }
        ggml_gallocr_free(alloc);
        return res;
    }
};

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* layernorm(ggml_context* c, const Model& m, const std::string& p, T* x) {   // nn.LayerNorm, eps 1e-5
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), m.get(p + ".weight")), m.get(p + ".bias"));
}

// PointGroupNorm: statistics over ALL points and the channels of a group (32 groups, at least 4 channels each),
// var = E[x^2] - mean^2 as upstream, eps 1e-6; then the affine `weights` / `bias`.
T* group_norm(ggml_context* c, const Model& m, const std::string& p, T* x) {
    const int64_t C = x->ne[0], M = x->ne[1];
    int64_t G = 32;
    if (4 * G > C) G = C / 4;
    const int64_t CP = C / G;
    const float n = (float)(CP * M);
    T* xs = ggml_reshape_3d(c, x, CP, G, M);
    // Sums per channel in chunks of points (transpose a chunk, sum its rows), then per group: the temporaries stay
    // chunk-sized at millions of points (docs/model-and-refine.md#hi3d: a whole-level graph needed 15.7 GB at 3.4 M points).
    T* s1 = nullptr;
    T* s2 = nullptr;
    for (int64_t r0 = 0; r0 < M; r0 += kChunk) {
        const int64_t nr = std::min<int64_t>(kChunk, M - r0);
        T* xt = ggml_cont(c, ggml_transpose(c, ggml_view_2d(c, x, C, nr, x->nb[1], (size_t)r0 * x->nb[1])));   // [nr, C]
        T* a = ggml_sum_rows(c, xt), *b = ggml_sum_rows(c, ggml_sqr(c, xt));                                  // [1, C]
        s1 = s1 ? ggml_add(c, s1, a) : a;
        s2 = s2 ? ggml_add(c, s2, b) : b;
    }
    auto group_sum = [&](T* per_ch) { return ggml_reshape_2d(c, ggml_sum_rows(c, ggml_reshape_2d(c, per_ch, CP, G)), 1, G); };
    T* mean = ggml_scale(c, group_sum(s1), 1.0f / n);
    T* ex2 = ggml_scale(c, group_sum(s2), 1.0f / n);
    T* var = ggml_sub(c, ex2, ggml_sqr(c, mean));
    T* sd = ggml_sqrt(c, ggml_scale_bias(c, var, 1.0f, 1e-6f));
    T* y = ggml_div(c, ggml_sub(c, xs, ggml_reshape_3d(c, mean, 1, G, 1)), ggml_reshape_3d(c, sd, 1, G, 1));
    y = ggml_reshape_2d(c, y, C, M);
    return ggml_add(c, ggml_mul(c, y, m.get(p + ".weights")), m.get(p + ".bias"));
}

struct Level {
    std::vector<std::array<int, 3>> coords;
    std::vector<int32_t> nbr;
    T* gnbr = nullptr;
};

// Submanifold conv (sparse_submconv's math: per tap, gather the neighbours and multiply) in chunks of output voxels,
// so no per-tap temporary is larger than kChunk points. The gather source (the input plus a zero row) stays whole.
T* conv(ggml_context* c, const Model& m, const std::string& p, T* x, const Level& L) {
    const int64_t N = (int64_t)L.coords.size();
    T* W = m.get(p + ".weight");                                                   // ggml [Ci, 27, Co]
    if (W->type != GGML_TYPE_F32) W = ggml_cast(c, W, GGML_TYPE_F32);
    const int64_t Ci = W->ne[0], Co = W->ne[2];
    T* zero = ggml_scale(c, ggml_view_2d(c, x, Ci, 1, x->nb[1], 0), 0.0f);
    T* xz = ggml_concat(c, x, ggml_cont(c, zero), 1);                             // [Ci, N + 1]
    T* out = nullptr;
    for (int64_t r0 = 0; r0 < N; r0 += kChunk) {
        const int64_t nr = std::min<int64_t>(kChunk, N - r0);
        T* acc = nullptr;
        for (int t = 0; t < 27; ++t) {
            T* idx = ggml_cont(c, ggml_view_1d(c, L.gnbr, nr, ((size_t)t * N + r0) * ggml_element_size(L.gnbr)));
            T* Wt = ggml_cont(c, ggml_view_2d(c, W, Ci, Co, W->nb[2], (size_t)t * W->nb[1]));   // [Ci, Co]
            T* o = ggml_mul_mat(c, Wt, ggml_get_rows(c, xz, idx));                            // [Co, nr]
            acc = acc ? ggml_add(c, acc, o) : o;
        }
        out = out ? ggml_concat(c, out, acc, 1) : acc;
    }
    return ggml_add(c, out, ggml_reshape_2d(c, m.get(p + ".bias"), Co, 1));
}

// SparseResnetBlock: shortcut (+ Linear when the width changes) + [GN, SiLU, conv, GN, SiLU, conv].
T* resblock(ggml_context* c, const Model& m, const std::string& p, T* x, const Level& L) {
    if ((int64_t)L.coords.size() > kSkipPoints) return x;
    T* sc = m.has(p + ".res_conv.weight") ? lin(c, m, p + ".res_conv", x) : x;
    T* h = conv(c, m, p + ".block.2", ggml_silu(c, group_norm(c, m, p + ".block.0", x)), L);
    h = conv(c, m, p + ".block.5", ggml_silu(c, group_norm(c, m, p + ".block.3", h)), L);
    return ggml_add(c, sc, h);
}

// PTv3's padding of a serialized order to whole windows (SerializedAttention.get_padding_and_inverse, one batch):
// N <= 48 -> one window of N; else ceil(N/48)*48 slots, the last window's tail repeating the previous window's.
struct Windows { std::vector<int32_t> order; std::vector<int32_t> back; int win = 0, count = 0; };

Windows windows(const std::vector<std::array<int, 3>>& coords, bool trans) {
    const int N = (int)coords.size();
    std::vector<uint64_t> code(N);
    for (int i = 0; i < N; ++i) {
        const auto& p = coords[i];
        code[i] = trans ? zorder(p[1], p[0], p[2]) : zorder(p[0], p[1], p[2]);
    }
    std::vector<int32_t> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return code[a] < code[b]; });
    Windows w;
    w.back.resize(N);
    for (int j = 0; j < N; ++j) w.back[ord[j]] = j;          // serialized_inverse (unpad is the identity for one batch)
    if (N <= kPatch) { w.win = N; w.count = 1; w.order = ord; return w; }
    const int Np = (N + kPatch - 1) / kPatch * kPatch;
    w.win = kPatch; w.count = Np / kPatch;
    w.order.resize(Np);
    for (int j = 0; j < Np; ++j) w.order[j] = ord[j < N ? j : j - kPatch];
    return w;
}

// SerializedAttention over windows: qkv -> gather in window order -> per-window softmax attention -> scatter back.
T* window_attn(ggml_context* c, const Model& m, const std::string& p, T* x, T* order, T* back, const Windows& w) {
    const int64_t C = x->ne[0], NH = 32, HD = C / NH, S = w.win, W = w.count;
    T* qkv = ggml_get_rows(c, lin(c, m, p + ".qkv", x), order);                // [3C, S*W]
    qkv = ggml_reshape_4d(c, qkv, HD, NH, 3, S * W);
    auto pick = [&](int s) {                                                    // -> [HD, NH, S, W]
        T* t = ggml_view_4d(c, qkv, HD, NH, 1, S * W, qkv->nb[1], qkv->nb[2], qkv->nb[3], s * qkv->nb[2]);
        return ggml_reshape_4d(c, ggml_cont(c, t), HD, NH, S, W);
    };
    T* q = ggml_cont(c, ggml_permute(c, pick(0), 0, 2, 1, 3));                 // [HD, S, NH, W]
    T* k = ggml_cont(c, ggml_permute(c, pick(1), 0, 2, 1, 3));
    T* v = ggml_cont(c, ggml_permute(c, pick(2), 1, 2, 0, 3));                 // [S, HD, NH, W]
    T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), nullptr, 1.0f / std::sqrt((float)HD), 0.0f);   // [S, S, NH, W]
    T* o = ggml_mul_mat(c, v, kq);                                              // [HD, S, NH, W]
    o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), C, S * W);   // [C, S*W]
    return lin(c, m, p + ".proj", ggml_get_rows(c, o, back));
}

// SparseAttentionBlock: x += LN(Linear(conv(x))); x += attn(LN(x)); x += MLP(LN(x)).
T* attn_block(ggml_context* c, const Model& m, const std::string& p, T* x, const Level& L, T* order, T* back,
              const Windows& w) {
    T* h = layernorm(c, m, p + ".cpe.2", lin(c, m, p + ".cpe.1", conv(c, m, p + ".cpe.0", x, L)));
    x = ggml_add(c, x, h);
    x = ggml_add(c, x, window_attn(c, m, p + ".attn", layernorm(c, m, p + ".norm1.0", x), order, back, w));
    h = lin(c, m, p + ".mlp.0.fc2", ggml_gelu_erf(c, lin(c, m, p + ".mlp.0.fc1", layernorm(c, m, p + ".norm2.0", x))));
    return ggml_add(c, x, h);
}

// SparseClsHead: GN, SiLU, conv -> 8 child logits.
T* head(ggml_context* c, const Model& m, const std::string& p, T* x, const Level& L) {
    return conv(c, m, p + ".cls_head.fc.2", ggml_silu(c, group_norm(c, m, p + ".cls_head.fc.0", x)), L);
}

// SerializedUnpooling, kept children only: child k of voxel i is (proj.weight rows k*C .. k*C+C) . feat_i at
// 2*coord_i + (k>>2, (k>>1)&1, k&1). `kept[k]` lists the parents whose logit k > 0. Children come out k-major.
T* children(Graph& g, const Model& m, const std::string& p, T* parent, const std::vector<std::vector<int32_t>>& kept) {
    T* W = m.get(p + ".proj.weight");                                           // ggml [C, 8C]
    const int64_t C = W->ne[0];
    T* out = nullptr;
    for (int k = 0; k < 8; ++k) {
        if (kept[k].empty()) continue;
        T* idx = g.input(GGML_TYPE_I32, (int64_t)kept[k].size(), 0, kept[k].data());
        T* Wk = ggml_view_2d(g.c, W, C, C, W->nb[1], (size_t)k * C * W->nb[1]);
        T* ch = ggml_mul_mat(g.c, Wk, ggml_get_rows(g.c, parent, idx));
        out = out ? ggml_concat(g.c, out, ch, 1) : ch;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ streaming
// Levels 1..3 (docs/model-and-refine.md#hi3d): features live on the host as [C, M] channel-major floats. GroupNorm + SiLU are done on the
// host (statistics in double, like upstream's E[x^2] - mean^2), and the result goes to ONE persistent f16 tensor on
// the GPU with a zero row appended. Each conv then runs in output chunks of kChunk points that gather from it, with
// only the chunk's neighbour slice uploaded. Device memory: that tensor plus one chunk's temporaries, so a level of
// 10+ M points fits the 16 GB card.

struct Persistent {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    T* t = nullptr;
    Persistent(const Model& m, ggml_type type, int64_t n0, int64_t n1) {
        ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        t = ggml_new_tensor_2d(ctx, type, n0, n1);
        buf = ggml_backend_alloc_ctx_tensors(ctx, m.backend);
        if (!buf) throw std::runtime_error("hi3d decoder: can't allocate a persistent tensor on the device");
    }
    ~Persistent() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
    Persistent(const Persistent&) = delete;
    Persistent& operator=(const Persistent&) = delete;
};

using Host = std::vector<float>;

// GroupNorm statistics over all points folded with the affine into y = x * a[c] + b[c], then SiLU, uploaded as f16.
std::unique_ptr<Persistent> gn_silu(const Model& m, const std::string& p, const Host& x, int64_t C) {
    const int64_t M = (int64_t)(x.size() / C);
    int64_t G = 32;
    if (4 * G > C) G = C / 4;
    const int64_t CP = C / G;
    const int64_t blocks = 256;
    std::vector<double> s1((size_t)blocks * C, 0.0), s2((size_t)blocks * C, 0.0);
    trellis::parallel_for(blocks, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t i0 = M * b / blocks, i1 = M * (b + 1) / blocks;
            double* a = &s1[(size_t)b * C];
            double* q = &s2[(size_t)b * C];
            for (int64_t i = i0; i < i1; ++i) {
                const float* r = &x[(size_t)i * C];
                for (int64_t c = 0; c < C; ++c) { a[c] += r[c]; q[c] += (double)r[c] * r[c]; }
            }
        }
    });
    const std::vector<float> w = trellis::tensor_to_f32(m.get(p + ".weights")), bias = trellis::tensor_to_f32(m.get(p + ".bias"));
    std::vector<float> ka(C), kb(C);
    const double n = (double)CP * M + 1e-6;                // counts + eps, as upstream
    for (int64_t g = 0; g < G; ++g) {
        double t1 = 0, t2 = 0;
        for (int64_t b = 0; b < blocks; ++b)
            for (int64_t c = g * CP; c < (g + 1) * CP; ++c) { t1 += s1[(size_t)b * C + c]; t2 += s2[(size_t)b * C + c]; }
        const double mean = t1 / n, var = t2 / n - mean * mean, inv = 1.0 / std::sqrt(var + 1e-6);
        for (int64_t c = g * CP; c < (g + 1) * CP; ++c) {
            ka[c] = (float)(w[c] * inv);
            kb[c] = (float)(bias[c] - mean * inv * w[c]);
        }
    }
    auto P = std::make_unique<Persistent>(m, GGML_TYPE_F16, C, M + 1);
    const int64_t rows = kChunk;
    std::vector<ggml_fp16_t> buf((size_t)std::min(rows, M + 1) * C);
    for (int64_t r0 = 0; r0 <= M; r0 += rows) {
        const int64_t nr = std::min(rows, M + 1 - r0);
        trellis::parallel_for(nr, [&](int64_t i0, int64_t i1) {
            std::vector<float> tmp(C);
            for (int64_t i = i0; i < i1; ++i) {
                const int64_t gi = r0 + i;
                if (gi == M) { std::fill(tmp.begin(), tmp.end(), 0.0f); }
                else {
                    const float* r = &x[(size_t)gi * C];
                    for (int64_t c = 0; c < C; ++c) { const float y = r[c] * ka[c] + kb[c]; tmp[c] = y / (1.0f + std::exp(-y)); }
                }
                ggml_fp32_to_fp16_row(tmp.data(), &buf[(size_t)i * C], C);
            }
        });
        ggml_backend_tensor_set(P->t, buf.data(), (size_t)r0 * C * sizeof(ggml_fp16_t), (size_t)nr * C * sizeof(ggml_fp16_t));
    }
    return P;
}

// Submanifold conv of the persistent input (zero row at M) in output chunks; `residual` [Co, M] is added when given.
Host conv_stream(const Model& m, const std::string& p, const Persistent& P, const std::vector<int32_t>& nbr, int64_t M,
                 const Host* residual) {
    const int64_t Ci = P.t->ne[0];
    const int64_t Co = m.get(p + ".weight")->ne[2];
    Host out((size_t)Co * M);
    std::vector<int32_t> idx;
    for (int64_t r0 = 0; r0 < M; r0 += kChunk) {
        const int64_t nr = std::min<int64_t>(kChunk, M - r0);
        idx.resize((size_t)27 * nr);
        for (int t = 0; t < 27; ++t) std::copy(&nbr[(size_t)t * M + r0], &nbr[(size_t)t * M + r0 + nr], &idx[(size_t)t * nr]);
        Graph g;
        T* gi = g.input(GGML_TYPE_I32, 27 * nr, 0, idx.data());
        T* W = m.get(p + ".weight");
        if (W->type != GGML_TYPE_F32) W = ggml_cast(g.c, W, GGML_TYPE_F32);
        T* acc = nullptr;
        for (int t = 0; t < 27; ++t) {
            T* it = ggml_cont(g.c, ggml_view_1d(g.c, gi, nr, (size_t)t * nr * sizeof(int32_t)));
            T* Wt = ggml_cont(g.c, ggml_view_2d(g.c, W, Ci, Co, W->nb[2], (size_t)t * W->nb[1]));
            T* o = ggml_mul_mat(g.c, Wt, ggml_get_rows(g.c, P.t, it));
            acc = acc ? ggml_add(g.c, acc, o) : o;
        }
        acc = ggml_add(g.c, acc, ggml_reshape_2d(g.c, m.get(p + ".bias"), Co, 1));
        if (residual) acc = ggml_add(g.c, acc, g.input(GGML_TYPE_F32, Co, nr, &(*residual)[(size_t)r0 * Co]));
        g.outputs = { acc };
        Host r = g.run(m)[0];
        std::copy(r.begin(), r.end(), out.begin() + (size_t)r0 * Co);
    }
    return out;
}

// A Linear over host features in chunks.
Host linear_stream(const Model& m, const std::string& p, const Host& x, int64_t Ci) {
    const int64_t M = (int64_t)(x.size() / Ci);
    const int64_t Co = m.get(p + ".weight")->ne[1];
    Host out((size_t)Co * M);
    for (int64_t r0 = 0; r0 < M; r0 += kChunk) {
        const int64_t nr = std::min<int64_t>(kChunk, M - r0);
        Graph g;
        g.outputs = { lin(g.c, m, p, g.input(GGML_TYPE_F32, Ci, nr, &x[(size_t)r0 * Ci])) };
        Host r = g.run(m)[0];
        std::copy(r.begin(), r.end(), out.begin() + (size_t)r0 * Co);
    }
    return out;
}

Host resblock_stream(const Model& m, const std::string& p, const Host& x, int64_t C, const std::vector<int32_t>& nbr) {
    const int64_t M = (int64_t)(x.size() / C);
    if (M > kSkipPoints) return x;
    const bool lin_sc = m.has(p + ".res_conv.weight");
    const Host sc = lin_sc ? linear_stream(m, p + ".res_conv", x, C) : Host();
    Host h;
    { auto P = gn_silu(m, p + ".block.0", x, C); h = conv_stream(m, p + ".block.2", *P, nbr, M, nullptr); }
    const int64_t Ch = (int64_t)(h.size() / M);
    auto P = gn_silu(m, p + ".block.3", h, Ch);
    return conv_stream(m, p + ".block.5", *P, nbr, M, lin_sc ? &sc : &x);
}

// GN, SiLU, conv: the up stages' heads and conv_out.
Host gn_conv_stream(const Model& m, const std::string& gn, const std::string& cv, const Host& x, int64_t C,
                    const std::vector<int32_t>& nbr) {
    const int64_t M = (int64_t)(x.size() / C);
    auto P = gn_silu(m, gn, x, C);
    return conv_stream(m, cv, *P, nbr, M, nullptr);
}

// Kept children of every parent (k-major), each child = proj slice k . parent feature; the parents stay on the device.
Host children_stream(const Model& m, const std::string& p, const Host& parent, int64_t C,
                     const std::vector<std::vector<int32_t>>& kept) {
    const int64_t Mp = (int64_t)(parent.size() / C);
    Persistent P(m, GGML_TYPE_F32, C, Mp);
    ggml_backend_tensor_set(P.t, parent.data(), 0, parent.size() * sizeof(float));
    size_t total = 0;
    for (auto& k : kept) total += k.size();
    Host out(total * C);
    size_t at = 0;
    for (int k = 0; k < 8; ++k)
        for (size_t r0 = 0; r0 < kept[k].size(); r0 += kChunk) {
            const int64_t nr = (int64_t)std::min<size_t>(kChunk, kept[k].size() - r0);
            Graph g;
            T* idx = g.input(GGML_TYPE_I32, nr, 0, &kept[k][r0]);
            T* W = m.get(p + ".proj.weight");
            T* Wk = ggml_view_2d(g.c, W, C, C, W->nb[1], (size_t)k * C * W->nb[1]);
            g.outputs = { ggml_mul_mat(g.c, Wk, ggml_get_rows(g.c, P.t, idx)) };
            Host r = g.run(m)[0];
            std::copy(r.begin(), r.end(), out.begin() + at);
            at += r.size();
        }
    return out;
}

} // namespace

Decoded decode(const Model& m, const std::vector<std::array<int, 3>>& coords0, const std::vector<float>& latents,
               int resolution, const std::function<void(int, int)>& on_level) {
    const std::string D = "decoder.";
    Level L;
    L.coords = coords0;
    std::vector<float> feats;                                                   // the current level's features
    std::vector<float> logits;
    int C = 0;
    std::vector<std::vector<int32_t>> kept;
    for (int level = 0; level < 4; ++level) {
        if (on_level) on_level(level, (int)L.coords.size());
        L.nbr = hi3d::neighbor_table(L.coords);
        const int M = (int)L.coords.size();
        const std::string s = D + "dec.dec" + std::to_string(3 - level);
        if (level > 0) {                                    // streamed: millions of points (docs/model-and-refine.md#hi3d)
            Host x = children_stream(m, D + "dec.dec" + std::to_string(4 - level) + ".up.upsample", feats, C, kept);
            for (const char* b : { ".block0", ".block1" }) {
                x = resblock_stream(m, s + b, x, C, L.nbr);
                C = (int)(x.size() / M);
            }
            if (level == 3) {
                feats = gn_conv_stream(m, D + "conv_out.conv.0", D + "conv_out.conv.2", x, C, L.nbr);
                break;
            }
            logits = gn_conv_stream(m, s + ".up.upsample.cls_head.fc.0", s + ".up.upsample.cls_head.fc.2", x, C, L.nbr);
            feats = std::move(x);
        }
        if (level == 0) {                                   // small: the whole level in one graph
            Graph g;
            L.gnbr = g.input(GGML_TYPE_I32, (int64_t)27 * M, 0, L.nbr.data());
            T* x;
            Windows w0, w1;
            x = g.input(GGML_TYPE_F32, 32, M, latents.data());
            x = conv(g.c, m, D + "z_to_f.conv.0", x, L);
            x = resblock(g.c, m, D + "mid.block_in", x, L);
            w0 = windows(L.coords, false);
            w1 = windows(L.coords, true);
            T* o0 = g.input(GGML_TYPE_I32, (int64_t)w0.order.size(), 0, w0.order.data());
            T* b0 = g.input(GGML_TYPE_I32, M, 0, w0.back.data());
            T* o1 = g.input(GGML_TYPE_I32, (int64_t)w1.order.size(), 0, w1.order.data());
            T* b1 = g.input(GGML_TYPE_I32, M, 0, w1.back.data());
            x = attn_block(g.c, m, D + "mid.block0", x, L, o0, b0, w0);
            x = attn_block(g.c, m, D + "mid.block1", x, L, o1, b1, w1);
            x = resblock(g.c, m, D + "mid.block_out", x, L);
            x = resblock(g.c, m, s + ".block0", x, L);
            x = resblock(g.c, m, s + ".block1", x, L);
            g.outputs = { x, head(g.c, m, s + ".up.upsample", x, L) };
            C = (int)x->ne[0];
            std::vector<std::vector<float>> r = g.run(m);
            feats = std::move(r[0]);
            logits = std::move(r[1]);
        }
        // the kept children, k-major, and their coords
        kept.assign(8, {});
        std::vector<std::array<int, 3>> next;
        for (int k = 0; k < 8; ++k)
            for (int i = 0; i < M; ++i)
                if (logits[(size_t)i * 8 + k] > 0.0f) {
                    kept[k].push_back(i);
                    const auto& p = L.coords[i];
                    next.push_back({ 2 * p[0] + (k >> 2), 2 * p[1] + ((k >> 1) & 1), 2 * p[2] + (k & 1) });
                }
        if (next.empty()) throw std::runtime_error("hi3d decoder: no voxels left after an up stage");
        L.coords = std::move(next);
    }
    Decoded d;
    d.resolution = resolution * 8;
    d.coords = std::move(L.coords);
    const size_t M = d.coords.size();
    d.sign_logits.resize(M * 8);
    d.sdf.resize(M * 8);
    d.deform.resize(M * 24);
    for (size_t i = 0; i < M; ++i) {                       // ConvOut split + Point.activate + deform denorm
        const float* f = &feats[i * 40];
        for (int k = 0; k < 8; ++k) d.sign_logits[i * 8 + k] = f[k];
        for (int k = 0; k < 8; ++k) d.sdf[i * 8 + k] = std::tanh(f[8 + k]);
        for (int k = 0; k < 24; ++k) d.deform[i * 24 + k] = 0.5f * std::tanh(f[16 + k]);
    }
    return d;
}

} // namespace hi3d

namespace hi3d {
std::vector<int32_t> neighbor_table(const std::vector<std::array<int, 3>>& coords) {
    const int N = (int)coords.size();
    std::unordered_map<uint64_t, int> at;
    at.reserve(coords.size() * 2);
    auto key = [](int x, int y, int z) { return ((uint64_t)(uint32_t)(x + 1) << 42) | ((uint64_t)(uint32_t)(y + 1) << 21) | (uint64_t)(uint32_t)(z + 1); };
    for (int i = 0; i < N; ++i) at.emplace(key(coords[i][0], coords[i][1], coords[i][2]), i);
    std::vector<int32_t> nbr((size_t)27 * N, N);
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 27; ++t) {
            const int o[3] = { t / 9 - 1, (t / 3) % 3 - 1, t % 3 - 1 };
            auto it = at.find(key(coords[i][0] + o[0], coords[i][1] + o[1], coords[i][2] + o[2]));
            if (it != at.end()) nbr[(size_t)t * N + i] = it->second;
        }
    return nbr;
}
} // namespace hi3d
