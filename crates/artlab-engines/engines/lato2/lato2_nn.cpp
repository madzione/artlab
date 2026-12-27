// lato2.cpp — layers shared by LATO.2's networks (see lato2_nn.h).
#include "lato2_nn.h"

#include "sparse.h"
#include "trellis_model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace lato2 {

static constexpr int kMaxNodes = 1 << 17;

Graph::Graph(const char* tag_) : tag(tag_) {
    const size_t meta = ggml_tensor_overhead() * kMaxNodes + ggml_graph_overhead_custom(kMaxNodes, false) + (1 << 20);
    c = ggml_init({ meta, nullptr, true });
}

Graph::~Graph() {
    if (alloc) ggml_gallocr_free(alloc);
    ggml_free(c);
}

T* Graph::input_f32(int64_t n0, int64_t n1, const float* data) {
    T* x = n1 > 0 ? ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(c, GGML_TYPE_F32, n0);
    ggml_set_input(x);
    inputs.push_back({ x, data });
    return x;
}

T* Graph::input_i32(int64_t n, const int32_t* data) {
    T* x = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_set_input(x);
    inputs.push_back({ x, data });
    return x;
}

std::vector<std::vector<float>> Graph::run(const Model& m) {
    if (!g) {
        model = &m;
        g = ggml_new_graph_custom(c, kMaxNodes, false);
        for (T* o : outputs) { ggml_set_output(o); ggml_build_forward_expand(g, o); }
        trellis::check_graph_supported(m.backend, g, tag);
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
        if (!ggml_gallocr_alloc_graph(alloc, g)) throw std::runtime_error(std::string(tag) + ": graph allocation failed");
    } else if (model != &m) {
        throw std::logic_error(std::string(tag) + ": graph run with another model");
    }
    for (auto& [t, d] : inputs) if (t->buffer) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));   // unused inputs stay unallocated
    if (ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error(std::string(tag) + ": compute failed");
    std::vector<std::vector<float>> res;
    for (T* o : outputs) {
        if (o->type != GGML_TYPE_F32) throw std::runtime_error(std::string(tag) + ": expected F32 output tensor");
        res.emplace_back(ggml_nelements(o));
        ggml_backend_tensor_get(o, res.back().data(), 0, res.back().size() * sizeof(float));
    }
    return res;
}

double Graph::activations_gb() const { return alloc ? ggml_gallocr_get_buffer_size(alloc, 0) / 1e9 : 0.0; }

// ------------------------------------------------------------------------------------------------ layers

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* ln(ggml_context* c, T* x, float eps) { return ggml_norm(c, x, eps); }

T* ln_affine(ggml_context* c, const Model& m, const std::string& p, T* x, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), m.get(p + ".weight")), m.get(p + ".bias"));
}

T* group_norm(ggml_context* c, const Model& m, const std::string& p, T* x, int groups, float eps) {
    const int64_t C = x->ne[0], N = x->ne[1];
    T* t = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, x)), N, 1, C);         // [N, 1, C]: groups along ne2
    t = ggml_group_norm(c, t, groups, eps);
    t = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, t, N, C)));               // [C, N]
    return ggml_add(c, ggml_mul(c, t, m.get(p + ".weight")), m.get(p + ".bias"));
}

T* modulate(ggml_context* c, T* x, T* shift, T* scale) {
    return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
}

T* chunk(ggml_context* c, T* v, int64_t rows, int k) {
    return ggml_view_1d(c, v, rows, (size_t)k * rows * ggml_element_size(v));
}

T* split_heads(ggml_context* c, T* x, int hd, int nh, int part) {
    const size_t es = ggml_element_size(x);
    return ggml_cont(c, ggml_view_3d(c, x, hd, nh, x->ne[1], hd * es, x->nb[1], (size_t)part * nh * hd * es));
}

T* rope(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t hd = x->ne[0], nh = x->ne[1], L = x->ne[2], half = hd / 2;
    T* xp = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, x, 2, half, nh * L), 1, 0, 2, 3));   // [half, 2, nh*L]
    T* x0 = ggml_view_3d(c, xp, half, nh, L, xp->nb[2], xp->nb[2] * nh, 0);
    T* x1 = ggml_view_3d(c, xp, half, nh, L, xp->nb[2], xp->nb[2] * nh, xp->nb[1]);
    T* cs = ggml_reshape_3d(c, cos, half, 1, L);
    T* sn = ggml_reshape_3d(c, sin, half, 1, L);
    T* ev = ggml_sub(c, ggml_mul(c, x0, cs), ggml_mul(c, x1, sn));
    T* od = ggml_add(c, ggml_mul(c, x1, cs), ggml_mul(c, x0, sn));
    T* out = ggml_concat(c, ggml_reshape_3d(c, ev, half, 1, nh * L), ggml_reshape_3d(c, od, half, 1, nh * L), 1);
    return ggml_reshape_3d(c, out, hd, nh, L);
}

T* deinterleave_gamma(ggml_context* c, T* gamma) {
    const int64_t hd = gamma->ne[0], nh = gamma->ne[1];
    T* g = gamma->type == GGML_TYPE_F32 ? gamma : ggml_cast(c, gamma, GGML_TYPE_F32);
    return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, g, 2, hd / 2, nh), 1, 0, 2, 3)), hd, nh);
}

T* attention(ggml_context* c, T* q, T* k, T* v, T* group_q, T* group_k) {
    const float scale = 1.0f / std::sqrt((float)q->ne[0]);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));      // [hd, Lq, nh]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));      // [hd, Lk, nh]
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));      // [Lk, hd, nh]
    const int64_t hd = q2->ne[0], Lq = q2->ne[1], nh = q2->ne[2], Lk = k2->ne[1];
    // Query chunks bound the [Lk, n, nh] score tile (and the [Lk, n] group mask) to ~1 GB; at most 256 chunks keep
    // the node count of a whole network in one graph bounded. Chunking is exact: softmax rows are per query.
    int64_t budget = 1024ll << 20;
    if (const char* e = getenv("LATO2_ATTN_CHUNK_MB")) budget = std::max<int64_t>(1, atoll(e)) << 20;
    int64_t nq = std::max<int64_t>(1, budget / std::max<int64_t>(Lk * (nh + (group_q ? 2 : 0)) * 4, 1));
    if (nq * 256 < Lq) nq = (Lq + 255) / 256;
    nq = std::min(nq, Lq);
    T* out = nullptr;
    for (int64_t q0 = 0; q0 < Lq; q0 += nq) {
        const int64_t n = std::min(nq, Lq - q0);
        T* qc = n == Lq ? q2 : ggml_cont(c, ggml_view_3d(c, q2, hd, n, nh, q2->nb[1], q2->nb[2], (size_t)q0 * q2->nb[1]));
        T* kq = ggml_mul_mat(c, k2, qc);                         // [Lk, n, nh]
        T* mask = nullptr;
        if (group_q && group_k) {
            T* gq = ggml_reshape_2d(c, ggml_view_1d(c, group_q, n, (size_t)q0 * ggml_element_size(group_q)), 1, n);
            T* gk = ggml_repeat(c, ggml_reshape_2d(c, group_k, Lk, 1), ggml_new_tensor_2d(c, GGML_TYPE_F32, Lk, n));
            // Group ids are integers: clamp(d², 0, 1) is 0 within a group, 1 across (ggml_step(ggml_abs) is wrong on
            // ggml-vulkan here, lato2-test-ops). -30000 keeps the mask f16-safe.
            T* d = ggml_sub(c, gk, gq);
            mask = ggml_scale(c, ggml_clamp(c, ggml_sqr(c, d), 0.0f, 1.0f), -30000.0f);
        }
        kq = ggml_soft_max_ext(c, kq, mask, scale, 0.0f);
        T* o = ggml_mul_mat(c, v2, kq);                          // [hd, n, nh]
        o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), hd * nh, n);
        out = out ? ggml_concat(c, out, o, 1) : o;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ host tables

void rope_tables(const std::vector<Coord>& coords, int hd, std::vector<float>& cos, std::vector<float>& sin) {
    const int half = hd / 2, fd = hd / 2 / 3;
    std::vector<double> f(fd);
    for (int j = 0; j < fd; ++j) f[j] = 1.0 / std::pow(10000.0, (double)j / fd);
    cos.assign((size_t)half * coords.size(), 1.0f);
    sin.assign((size_t)half * coords.size(), 0.0f);
    for (size_t n = 0; n < coords.size(); ++n)
        for (int a = 0; a < 3; ++a)
            for (int j = 0; j < fd; ++j) {
                const double ph = coords[n][a] * f[j];
                cos[n * half + a * fd + j] = (float)std::cos(ph);
                sin[n * half + a * fd + j] = (float)std::sin(ph);
            }
}

std::vector<float> abs_pos_embed(const std::vector<Coord>& coords, int C) {
    const int fd = C / 3 / 2;
    std::vector<double> f(fd);
    for (int j = 0; j < fd; ++j) f[j] = 1.0 / std::pow(10000.0, (double)j / fd);
    std::vector<float> out((size_t)C * coords.size(), 0.0f);
    for (size_t n = 0; n < coords.size(); ++n)
        for (int a = 0; a < 3; ++a)
            for (int j = 0; j < fd; ++j) {
                const double ph = coords[n][a] * f[j];
                out[n * C + a * 2 * fd + j] = (float)std::sin(ph);
                out[n * C + a * 2 * fd + fd + j] = (float)std::cos(ph);
            }
    return out;
}

std::vector<float> timestep_freq(float t) {
    std::vector<float> out(256);
    for (int j = 0; j < 128; ++j) {
        const float f = std::exp(-std::log(10000.0f) * j / 128.0f);
        out[j] = std::cos(t * f);
        out[128 + j] = std::sin(t * f);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ convolution

T* gconv(ggml_context* c, const Model& m, const std::string& p, T* in, T* nbr, int64_t Nout) {
    T* W = m.get(p + ".weight");                                 // ne [Ci, 27, Co]
    const int64_t Ci = W->ne[0], Co = W->ne[2];
    if (in->ne[0] != Ci) throw std::runtime_error(p + ": input has " + std::to_string(in->ne[0]) + " channels, kernel " + std::to_string(Ci));
    T* zero = ggml_scale(c, ggml_view_2d(c, in, Ci, 1, in->nb[1], 0), 0.0f);
    T* fz = ggml_concat(c, in, ggml_cont(c, zero), 1);          // [Ci, Nin + 1]: the last row is the "no neighbour" zero
    T* acc = nullptr;
    for (int t = 0; t < 27; ++t) {
        T* idx = ggml_cont(c, ggml_view_1d(c, nbr, Nout, (size_t)t * Nout * ggml_element_size(nbr)));
        T* g = ggml_get_rows(c, fz, idx);                        // [Ci, Nout]
        T* Wt = ggml_cont(c, ggml_view_2d(c, W, Ci, Co, W->nb[2], (size_t)t * W->nb[1]));
        T* o = ggml_mul_mat(c, Wt, g);                           // [Co, Nout]
        acc = acc ? ggml_add(c, acc, o) : o;
    }
    if (T* b = m.try_get(p + ".bias")) acc = ggml_add(c, acc, b);
    return acc;
}

std::vector<int32_t> nbr_submanifold(const std::vector<Coord>& coords) { return trellis::build_neighbor_table(coords); }

std::vector<int32_t> nbr_dense(int res) {
    const int64_t N = (int64_t)res * res * res;
    std::vector<int32_t> nbr((size_t)27 * N);
    for (int x = 0; x < res; ++x)
        for (int y = 0; y < res; ++y)
            for (int z = 0; z < res; ++z) {
                const int64_t o = ((int64_t)x * res + y) * res + z;
                for (int t = 0; t < 27; ++t) {
                    const int a = x + t / 9 - 1, b = y + (t / 3) % 3 - 1, d = z + t % 3 - 1;
                    const bool in = a >= 0 && a < res && b >= 0 && b < res && d >= 0 && d < res;
                    nbr[(size_t)t * N + o] = in ? (int32_t)(((int64_t)a * res + b) * res + d) : (int32_t)N;
                }
            }
    return nbr;
}

std::vector<int32_t> nbr_dense_stride2(int in_res) {
    const int r = in_res / 2;
    const int64_t Nin = (int64_t)in_res * in_res * in_res, N = (int64_t)r * r * r;
    std::vector<int32_t> nbr((size_t)27 * N);
    for (int x = 0; x < r; ++x)
        for (int y = 0; y < r; ++y)
            for (int z = 0; z < r; ++z) {
                const int64_t o = ((int64_t)x * r + y) * r + z;
                for (int t = 0; t < 27; ++t) {
                    const int a = 2 * x + t / 9 - 1, b = 2 * y + (t / 3) % 3 - 1, d = 2 * z + t % 3 - 1;
                    const bool in = a >= 0 && a < in_res && b >= 0 && b < in_res && d >= 0 && d < in_res;
                    nbr[(size_t)t * N + o] = in ? (int32_t)(((int64_t)a * in_res + b) * in_res + d) : (int32_t)Nin;
                }
            }
    return nbr;
}

} // namespace lato2

namespace lato2 {
void debug_stats(const char* name, const std::vector<float>& v) {
    if (!getenv("LATO2_DEBUG") || v.empty()) return;
    double s = 0, s2 = 0;
    float lo = v[0], hi = v[0];
    for (float x : v) { s += x; s2 += (double)x * x; lo = std::min(lo, x); hi = std::max(hi, x); }
    const double mean = s / v.size();
    printf("[lato2] debug %s: n %zu mean %.4g std %.4g min %.4g max %.4g\n", name, v.size(), mean, std::sqrt(std::max(0.0, s2 / v.size() - mean * mean)), lo, hi);
}
}
