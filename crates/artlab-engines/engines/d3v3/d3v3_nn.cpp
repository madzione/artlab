// d3v3 engine: shared graph helpers (see d3v3_nn.h). Apache-2.0.
#include "d3v3_nn.h"

#include "trellis_model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace d3v3 {

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* layernorm(ggml_context* c, T* x, float eps, T* w, T* b) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

T* head_norm(ggml_context* c, T* x, int D, int H, float eps, T* w, T* b) {
    const int64_t N = ggml_nelements(x) / ((int64_t)D * H);
    T* h = ggml_reshape_3d(c, ggml_cont(c, x), D, H, N);
    h = b ? ggml_norm(c, h, eps) : ggml_rms_norm(c, h, eps);
    h = ggml_mul(c, h, w);
    if (b) h = ggml_add(c, h, b);
    return h;
}

T* attention(ggml_context* c, T* q, T* k, T* v, float scale, int64_t max_scores) {
    const int64_t D = q->ne[0], H = q->ne[1], Nq = q->ne[2], Nk = k->ne[2];
    if (scale == 0.0f) scale = 1.0f / std::sqrt((float)D);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [D, Nq, H]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));   // [D, Nk, H]
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));   // [Nk, D, H]
    const int64_t qc = std::max<int64_t>(1, std::min<int64_t>(Nq, max_scores / (Nk * H)));
    T* out = nullptr;
    for (int64_t q0 = 0; q0 < Nq; q0 += qc) {
        const int64_t n = std::min(qc, Nq - q0);
        T* qs = (n == Nq) ? q2 : ggml_cont(c, ggml_view_3d(c, q2, D, n, H, q2->nb[1], q2->nb[2], q0 * q2->nb[1]));
        T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, qs), nullptr, scale, 0.0f);   // [Nk, n, H]
        T* o = ggml_mul_mat(c, v2, kq);                                                 // [D, n, H]
        o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), D * H, n);
        out = out ? ggml_concat(c, out, o, 1) : o;
    }
    return out;
}

T* Inputs::f32(ggml_context* c, const float* data, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    T* t = ggml_new_tensor_4d(c, GGML_TYPE_F32, n0, n1, n2, n3);
    ggml_set_input(t);
    list.push_back({ t, data });
    return t;
}

T* Inputs::i32(ggml_context* c, const int32_t* data, int64_t n0) {
    T* t = ggml_new_tensor_1d(c, GGML_TYPE_I32, n0);
    ggml_set_input(t);
    list.push_back({ t, data });
    return t;
}

Graph::Graph(const Model& m, const char* tag, const std::function<std::vector<T*>(ggml_context*, Inputs&)>& build)
    : m_(m), tag_(tag) {
    const size_t nodes = 65536;
    const size_t meta = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false) + (1 << 20);
    ctx_ = ggml_init({ meta, nullptr, true });
    if (!ctx_) throw std::runtime_error(tag_ + ": ggml_init failed");
    try {
        outs_ = build(ctx_, in_);
        g_ = ggml_new_graph_custom(ctx_, nodes, false);
        for (T* o : outs_) {
            ggml_set_output(o);
            ggml_build_forward_expand(g_, o);
        }
        trellis::check_graph_supported(m.backend, g_, tag);
        alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
        if (!alloc_ || !ggml_gallocr_alloc_graph(alloc_, g_)) throw std::runtime_error(tag_ + ": graph allocation failed");
        act_ = ggml_gallocr_get_buffer_size(alloc_, 0);
    } catch (...) {
        if (alloc_) { ggml_gallocr_free(alloc_); alloc_ = nullptr; }
        if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
        throw;
    }
}

Graph::~Graph() {
    if (alloc_) ggml_gallocr_free(alloc_);
    if (ctx_) ggml_free(ctx_);
}

std::vector<std::vector<float>> Graph::run(const std::vector<const void*>& data) {
    for (size_t i = 0; i < in_.list.size(); ++i) {
        const void* d = (i < data.size() && data[i]) ? data[i] : in_.list[i].second;
        ggml_backend_tensor_set(in_.list[i].first, d, 0, ggml_nbytes(in_.list[i].first));
    }
    if (ggml_backend_graph_compute(m_.backend, g_) != GGML_STATUS_SUCCESS) throw std::runtime_error(tag_ + ": compute failed");
    std::vector<std::vector<float>> res;
    for (T* o : outs_) {
        if (o->type != GGML_TYPE_F32) throw std::runtime_error(tag_ + ": expected F32 output tensor");
        res.emplace_back(ggml_nelements(o));
        ggml_backend_tensor_get(o, res.back().data(), 0, res.back().size() * sizeof(float));
    }
    return res;
}

Exec::Exec(const Model& m) : m_(m) {
    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!alloc_) throw std::runtime_error("ggml_gallocr_new failed");
}
Exec::~Exec() { if (alloc_) ggml_gallocr_free(alloc_); }

std::vector<std::vector<float>> Exec::run(const char* tag, const std::function<void(ggml_context*, Io&)>& build) {
    const size_t nodes = 32768;
    const size_t meta = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false) + (1 << 20);
    struct CtxGuard {
        ggml_context* c = nullptr;
        ~CtxGuard() { if (c) ggml_free(c); }
    } cg{ ggml_init({ meta, nullptr, true }) };
    if (!cg.c) throw std::runtime_error(std::string(tag) + ": ggml_init failed");
    Io io;
    build(cg.c, io);
    ggml_cgraph* g = ggml_new_graph_custom(cg.c, nodes, false);
    for (T* o : io.read) ggml_set_output(o);
    for (T* o : io.nodes) ggml_build_forward_expand(g, o);
    for (T* o : io.read) ggml_build_forward_expand(g, o);
    trellis::check_graph_supported(m_.backend, g, tag);
    if (!ggml_gallocr_alloc_graph(alloc_, g)) throw std::runtime_error(std::string(tag) + ": graph allocation failed");
    peak_ = std::max(peak_, ggml_gallocr_get_buffer_size(alloc_, 0));
    for (auto& [t, d] : io.list) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
    if (ggml_backend_graph_compute(m_.backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error(std::string(tag) + ": compute failed");
    std::vector<std::vector<float>> res;
    for (T* o : io.read) {
        if (o->type != GGML_TYPE_F32) throw std::runtime_error(std::string(tag) + ": expected F32 output tensor");
        res.emplace_back(ggml_nelements(o));
        ggml_backend_tensor_get(o, res.back().data(), 0, res.back().size() * sizeof(float));
    }
    return res;
}

Persist::~Persist() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

T* Persist::make(ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    if (!ctx_) ctx_ = ggml_init({ ggml_tensor_overhead() * 256, nullptr, true });
    return ggml_new_tensor_4d(ctx_, type, n0, n1, n2, n3);
}

void Persist::alloc(const Model& m) {
    buf_ = ggml_backend_alloc_ctx_tensors(ctx_, m.backend);
    if (!buf_) throw std::runtime_error("persistent tensors: allocation failed");
}

size_t Persist::bytes() const { return buf_ ? ggml_backend_buffer_get_size(buf_) : 0; }

std::vector<std::vector<float>> run_graph(const Model& m, const char* tag,
                                          const std::function<std::vector<T*>(ggml_context*, Inputs&)>& build,
                                          size_t* activations) {
    Graph g(m, tag, build);
    if (activations) *activations = g.activations();
    return g.run();
}

std::vector<float> timestep_embedding(float t, int dim) {
    const int half = dim / 2;
    std::vector<float> e(dim, 0.0f);
    for (int j = 0; j < half; ++j) {
        const float f = std::exp(-std::log(10000.0f) * (float)j / (float)half);
        e[j] = std::sin(t * f);
        e[half + j] = std::cos(t * f);
    }
    return e;
}

std::vector<float> randn(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

void progress(const char* stage, int done, int total) {
    printf("[d3v3] %s %d/%d\n", stage, done, total);
    fflush(stdout);
}

} // namespace d3v3
