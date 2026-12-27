// hi3d-test-bigops: runs the ops the decoder's finest level uses on a [C, M] tensor, on the GPU and on ggml's CPU
// backend, and prints the relative difference of each (docs/model-and-refine.md#hi3d: pass 2 decoded wrongly on Vulkan at M = 3.4 M).
// usage: hi3d-test-bigops [M=3400000] [C=128]
#include "trellis_model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

using T = ggml_tensor;

static std::vector<float> run(ggml_backend_t be, const std::function<T*(ggml_context*, std::vector<std::pair<T*, const void*>>&)>& build) {
    ggml_context* c = ggml_init({ ggml_tensor_overhead() * 256 + ggml_graph_overhead() + (1 << 20), nullptr, true });
    std::vector<std::pair<T*, const void*>> in;
    T* out = build(c, in);
    ggml_set_output(out);
    ggml_cgraph* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, out);
    ggml_gallocr_t a = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(a, g)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    for (auto& [t, d] : in) if (t->buffer) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
    ggml_backend_graph_compute(be, g);
    std::vector<float> r(ggml_nelements(out));
    ggml_backend_tensor_get(out, r.data(), 0, r.size() * 4);
    ggml_gallocr_free(a);
    ggml_free(c);
    return r;
}

int main(int argc, char** argv) {
    const int64_t M = argc > 1 ? atoll(argv[1]) : 3400000, C = argc > 2 ? atoll(argv[2]) : 128;
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 12);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0, 1);
    std::uniform_int_distribution<int32_t> ui(0, (int32_t)M - 1);
    std::vector<float> x((size_t)C * M), w((size_t)C * C), s(C);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w) v = nd(rng) / std::sqrt((float)C);
    for (auto& v : s) v = nd(rng);
    std::vector<int32_t> idx(M);
    for (auto& v : idx) v = ui(rng);
    struct Op { const char* name; std::function<T*(ggml_context*, T*, T*, T*, T*)> f; };
    const std::vector<Op> ops = {
        { "silu", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_silu(c, x); } },
        { "sqr", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_sqr(c, x); } },
        { "mul bcast", [](ggml_context* c, T* x, T*, T* s, T*) { return ggml_mul(c, x, s); } },
        { "add", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_add(c, x, x); } },
        { "transpose cont", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_cont(c, ggml_transpose(c, x)); } },
        { "sum_rows(T)", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_sum_rows(c, ggml_cont(c, ggml_transpose(c, x))); } },
        { "sum_rows", [](ggml_context* c, T* x, T*, T*, T*) { return ggml_sum_rows(c, x); } },
        { "div bcast3", [&](ggml_context* c, T* x, T*, T* s, T*) {
              T* x3 = ggml_reshape_3d(c, x, 4, C / 4, M);
              return ggml_div(c, x3, ggml_reshape_3d(c, ggml_view_1d(c, s, C / 4, 0), 1, C / 4, 1)); } },
        { "get_rows", [](ggml_context* c, T* x, T*, T*, T* i) { return ggml_get_rows(c, x, i); } },
        { "mul_mat", [](ggml_context* c, T* x, T* w, T*, T*) { return ggml_mul_mat(c, w, x); } },
        { "concat", [](ggml_context* c, T* x, T*, T*, T*) {
              T* z = ggml_scale(c, ggml_view_2d(c, x, x->ne[0], 1, x->nb[1], 0), 0.0f);
              return ggml_concat(c, x, ggml_cont(c, z), 1); } },
    };
    printf("M=%lld C=%lld (%.0f M elements)\n", (long long)M, (long long)C, C * M / 1e6);
    for (const Op& op : ops) {
        auto build = [&](ggml_context* c, std::vector<std::pair<T*, const void*>>& in) {
            T* gx = ggml_new_tensor_2d(c, GGML_TYPE_F32, C, M); ggml_set_input(gx); in.push_back({ gx, x.data() });
            T* gw = ggml_new_tensor_2d(c, GGML_TYPE_F32, C, C); ggml_set_input(gw); in.push_back({ gw, w.data() });
            T* gs = ggml_new_tensor_1d(c, GGML_TYPE_F32, C); ggml_set_input(gs); in.push_back({ gs, s.data() });
            T* gi = ggml_new_tensor_1d(c, GGML_TYPE_I32, M); ggml_set_input(gi); in.push_back({ gi, idx.data() });
            return op.f(c, gx, gw, gs, gi);
        };
        const std::vector<float> a = run(gpu, build), b = run(cpu, build);
        double d2 = 0, r2 = 0; size_t bad = 0, first = (size_t)-1;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - b[i];
            d2 += d * d; r2 += (double)b[i] * b[i];
            if (std::fabs(d) > 1e-3 * (1 + std::fabs(b[i]))) { bad++; if (first == (size_t)-1) first = i; }
        }
        printf("%-16s rel rms %.2e  bad %zu/%zu  first bad at %lld\n", op.name, std::sqrt(d2 / (r2 + 1e-30)), bad, a.size(),
               first == (size_t)-1 ? -1LL : (long long)first);
    }
    return 0;
}
