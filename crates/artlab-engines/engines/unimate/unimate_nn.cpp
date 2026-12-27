// unimate.cpp — model loading, the graph runner and shared layers (see unimate_nn.h).
#include "unimate_nn.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace unimate {

bool debug() { return std::getenv("UNIMATE_DEBUG") != nullptr; }

void debug_stats(const char* name, const std::vector<float>& v) {
    if (!debug() || v.empty()) return;
    double s = 0, s2 = 0;
    float lo = v[0], hi = v[0];
    for (float x : v) { s += x; s2 += double(x) * x; lo = std::min(lo, x); hi = std::max(hi, x); }
    const double mean = s / v.size();
    std::fprintf(stderr, "[unimate] %s: n %zu mean %.6g std %.6g min %.6g max %.6g\n", name, v.size(), mean,
                 std::sqrt(std::max(0.0, s2 / v.size() - mean * mean)), lo, hi);
}

// ------------------------------------------------------------------------------------------------ backend, model

Backend::Backend(bool force_cpu) {
#ifdef GGML_USE_VULKAN
    // ggml-vulkan's f32 matmul stages its tiles in f16 when the device has f16 or cooperative matrices (errors of
    // 1e-3 relative, docs/rig-and-moves.md#any-shape). Exact f32 unless UNIMATE_VK_F16 is set; read once, when the device is created.
    if (!std::getenv("UNIMATE_VK_F16")) {
        setenv("GGML_VK_DISABLE_COOPMAT", "1", 0);
        setenv("GGML_VK_DISABLE_F16", "1", 0);
    }
    if (!force_cpu) {
        const int n = ggml_backend_vk_get_device_count();
        if (n > 0) {
            int chosen = 0;
            size_t best_mem = 0;
            for (int i = 0; i < n; ++i) {
                size_t free_b = 0, total_b = 0;
                ggml_backend_vk_get_device_memory(i, &free_b, &total_b);
                if (total_b > best_mem) { best_mem = total_b; chosen = i; }
            }
            be = ggml_backend_vk_init(chosen);
            gpu = be != nullptr;
        }
    }
#else
    (void)force_cpu;
#endif
    if (!be) {
        be = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(be, (int)std::max(1u, std::thread::hardware_concurrency()));
    }
    if (!be) throw std::runtime_error("no ggml backend");
}

Backend::~Backend() { if (be) ggml_backend_free(be); }

Model::Model(const Backend& b, const std::string& path) : backend(b) {
    ggml_context* meta_ctx = nullptr;
    gguf_init_params gp{ true, &meta_ctx };
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) throw std::runtime_error("cannot read GGUF " + path);
    try {
        for (int64_t k = 0; k < gguf_get_n_kv(g); ++k)
            if (gguf_get_kv_type(g, k) == GGUF_TYPE_STRING) meta[gguf_get_key(g, k)] = gguf_get_val_str(g, k);
        const int64_t n = gguf_get_n_tensors(g);
        ctx = ggml_init({ ggml_tensor_overhead() * (size_t)(n + 1), nullptr, true });
        if (!ctx) throw std::runtime_error("ggml_init failed for " + path);
        for (int64_t i = 0; i < n; ++i) {
            const char* name = gguf_get_tensor_name(g, i);
            T* src = ggml_get_tensor(meta_ctx, name);
            if (!src) throw std::runtime_error("missing metadata tensor " + std::string(name));
            T* t = ggml_dup_tensor(ctx, src);
            ggml_set_name(t, name);
            tensors[name] = t;
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, b.be);
        if (!buf) throw std::runtime_error("cannot allocate the weights of " + path);
        std::ifstream f(path, std::ios::binary);
        const size_t base = gguf_get_data_offset(g);
        std::vector<char> tmp;
        for (int64_t i = 0; i < n; ++i) {
            T* t = tensors[gguf_get_tensor_name(g, i)];
            tmp.resize(ggml_nbytes(t));
            f.seekg((std::streamoff)(base + gguf_get_tensor_offset(g, i)));
            f.read(tmp.data(), (std::streamsize)tmp.size());
            if (!f) throw std::runtime_error("short read in " + path);
            ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
        }
        gguf_free(g);
        if (meta_ctx) ggml_free(meta_ctx);
    } catch (...) {
        gguf_free(g);
        if (meta_ctx) ggml_free(meta_ctx);
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        throw;
    }
}

Model::~Model() {
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
}

T* Model::try_get(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second;
}

T* Model::get(const std::string& name) const {
    T* t = try_get(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return t;
}

size_t Model::n_params() const {
    size_t s = 0;
    for (auto& [_, t] : tensors) s += (size_t)ggml_nelements(t);
    return s;
}

// ------------------------------------------------------------------------------------------------ graph runner

static constexpr int kMaxNodes = 1 << 16;

Graph::Graph() {
    const size_t meta = ggml_tensor_overhead() * kMaxNodes + ggml_graph_overhead_custom(kMaxNodes, false) + (1 << 20);
    c = ggml_init({ meta, nullptr, true });
    if (!c) throw std::runtime_error("ggml_init failed for graph");
}

Graph::~Graph() {
    if (alloc) ggml_gallocr_free(alloc);
    if (c) ggml_free(c);
}

T* Graph::input_f32(std::vector<int64_t> ne, const float* data) {
    ne.resize(4, 1);
    T* x = ggml_new_tensor_4d(c, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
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

std::vector<std::vector<float>> Graph::run(const Backend& b) {
    if (!g) {
        backend = &b;
        g = ggml_new_graph_custom(c, kMaxNodes, false);
        for (T* o : outputs) { ggml_set_output(o); ggml_build_forward_expand(g, o); }
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            T* node = ggml_graph_node(g, i);
            if (!ggml_backend_supports_op(b.be, node))
                {
                std::string why = std::string("the backend can't run ") + ggml_op_desc(node) + " (" + node->name + ")";
                for (int s = 0; s < 2 && node->src[s]; ++s) {
                    T* x = node->src[s];
                    char b[200];
                    std::snprintf(b, sizeof b, " src%d %s [%lld %lld %lld %lld] %s%s", s, x->name, (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3], ggml_type_name(x->type), ggml_is_contiguous(x) ? "" : " non-contiguous");
                    why += b;
                }
                throw std::runtime_error(why);
            }
        }
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b.be));
        if (!ggml_gallocr_alloc_graph(alloc, g)) throw std::runtime_error("graph allocation failed");
    } else if (backend != &b) {
        throw std::logic_error("graph run on another backend");
    }
    for (auto& [t, d] : inputs) if (t->buffer) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
    if (ggml_backend_graph_compute(b.be, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
    std::vector<std::vector<float>> res;
    for (T* o : outputs) {
        if (o->type != GGML_TYPE_F32) throw std::runtime_error("expected F32 output tensor");
        res.emplace_back(ggml_nelements(o));
        ggml_backend_tensor_get(o, res.back().data(), 0, res.back().size() * sizeof(float));
    }
    return res;
}

// ------------------------------------------------------------------------------------------------ layers

T* mm(ggml_context* c, T* a, T* b) {
    T* r = ggml_mul_mat(c, a, b);
    ggml_mul_mat_set_prec(r, GGML_PREC_F32);
    return r;
}

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    // Flattened to 2-D: ggml-vulkan's f32 matmul (with f16 off) doesn't broadcast a 2-D weight over a 4-D input.
    T* w = m.get(p + ".weight");
    T* x2 = ggml_reshape_2d(c, ggml_is_contiguous(x) ? x : ggml_cont(c, x), x->ne[0], ggml_nelements(x) / x->ne[0]);
    T* y = ggml_reshape_4d(c, mm(c, w, x2), w->ne[1], x->ne[1], x->ne[2], x->ne[3]);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* rms(ggml_context* c, const Model& m, const std::string& p, T* x, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), m.get(p));
}

T* modulate(ggml_context* c, T* x, T* shift, T* scale) {
    return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
}

T* rows(ggml_context* c, T* x, int64_t n_rows, int k) {
    T* v = ggml_view_4d(c, x, n_rows, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], (size_t)k * n_rows * x->nb[0]);
    return ggml_cont(c, v);
}

T* swiglu(ggml_context* c, T* x) {
    const int64_t h = x->ne[0] / 2;
    return ggml_swiglu_split(c, rows(c, x, h, 0), rows(c, x, h, 1));
}

T* gelu_tanh(ggml_context* c, T* x) {
    // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    T* x3 = ggml_mul(c, ggml_sqr(c, x), x);
    T* inner = ggml_scale(c, ggml_add(c, x, ggml_scale(c, x3, 0.044715f)), 0.7978845608028654f);
    return ggml_mul(c, ggml_scale(c, x, 0.5f), ggml_scale_bias(c, ggml_tanh(c, inner), 1.0f, 1.0f));
}

T* attention(ggml_context* c, T* q, T* k, T* v, float scale, T* bias) {
    const int64_t hd = q->ne[0], nh = q->ne[1], Lq = q->ne[2], B = q->ne[3], Lk = k->ne[2];
    T* qp = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [hd, Lq, nh, B]
    T* kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));   // [hd, Lk, nh, B]
    T* kq = mm(c, kp, qp);                        // [Lk, Lq, nh, B]
    kq = ggml_scale(c, kq, scale);
    if (bias) kq = ggml_add(c, kq, bias);
    kq = ggml_soft_max(c, kq);
    T* vt = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));   // [Lk, hd, nh, B]
    T* o = mm(c, vt, kq);                         // [hd, Lq, nh, B]
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));       // [hd, nh, Lq, B]
    (void)Lk;
    return ggml_reshape_3d(c, o, hd * nh, Lq, B);
}

T* torch_mha(ggml_context* c, const Model& m, const std::string& p, T* q_in, T* k_in, T* v_in, int nh) {
    T* w = m.get(p + ".in_proj_weight");
    T* b = m.get(p + ".in_proj_bias");
    const int64_t C = w->ne[0];
    auto proj = [&](T* x, int part) {
        T* wp = ggml_view_2d(c, w, C, C, w->nb[1], (size_t)part * C * w->nb[1]);
        T* bp = ggml_view_1d(c, b, C, (size_t)part * C * b->nb[0]);
        return ggml_add(c, mm(c, wp, x), bp);
    };
    const int64_t hd = C / nh;
    auto heads = [&](T* x) { return ggml_reshape_4d(c, x, hd, nh, x->ne[1], x->ne[2]); };
    T* q = heads(proj(q_in, 0));
    T* k = heads(proj(k_in, 1));
    T* v = heads(proj(v_in, 2));
    T* o = attention(c, q, k, v, 1.0f / std::sqrt((float)hd));
    return lin(c, m, p + ".out_proj", o);
}

} // namespace unimate
