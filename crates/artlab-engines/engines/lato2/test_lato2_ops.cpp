// lato2-test-ops: the shared layers of lato2_nn against plain host implementations, on the CPU backend (or the GPU
// with `--gpu`). RoPE + per-head RMS norm with gamma, windowed attention, GroupNorm, gather convolution and
// subdivide-style repeats. Prints the largest error per check and exits 1 when one is off.
#include "lato2_nn.h"
#include "trellis_model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace lato2;

static std::mt19937 rng(3);
static std::vector<float> randn(size_t n) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
static int failures = 0;
// GPU matmuls run at reduced precision (f16 inputs on ggml-vulkan): their tolerances are this much looser.
static float tol_scale = 1.0f;
static void check(const char* name, const std::vector<float>& got, const std::vector<float>& want, float tol) {
    double worst = got.size() == want.size() ? 0.0 : INFINITY;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) worst = std::max(worst, (double)std::fabs(got[i] - want[i]));
    const bool ok = worst <= tol * tol_scale;
    failures += !ok;
    printf("%-28s max |d| %.3g %s\n", name, worst, ok ? "ok" : "FAILED");
    fflush(stdout);
}

// Frees a test model's weights but not the shared backend (Model::free would free that too).
static void drop(trellis::Model& m) {
    ggml_backend_buffer_free(m.buffer);
    ggml_free(m.meta);
}

// A Model holding the given f32 tensors (ggml ne order) on `backend`.
static trellis::Model model(ggml_backend_t backend, const std::vector<std::pair<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>>& ts) {
    trellis::Model m;
    m.backend = backend;
    m.meta = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
    for (auto& [name, t] : ts) {
        auto& ne = t.first;
        ggml_tensor* x = ggml_new_tensor(m.meta, GGML_TYPE_F32, (int)ne.size(), ne.data());
        ggml_set_name(x, name.c_str());
        m.tensors[name] = x;
    }
    m.buffer = ggml_backend_alloc_ctx_tensors(m.meta, backend);
    for (auto& [name, t] : ts) ggml_backend_tensor_set(m.tensors[name], t.second.data(), 0, t.second.size() * 4);
    return m;
}

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && !strcmp(argv[1], "--gpu");
    tol_scale = gpu ? 50.0f : 1.0f;
    ggml_backend_t be = ggml_backend_init_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) { fprintf(stderr, "no backend\n"); return 1; }
    printf("backend %s\n", ggml_backend_name(be));
    fflush(stdout);

    // ---- RoPE (interleaved pairs, 3D phases) then per-head RMS norm with gamma: compare all q·k dot products.
    {
        const int hd = 64, nh = 3, L = 7;
        std::vector<Coord> co;
        for (int i = 0; i < L; ++i) co.push_back({ (int)(rng() % 64), (int)(rng() % 64), (int)(rng() % 64) });
        std::vector<float> q = randn((size_t)hd * nh * L), k = randn((size_t)hd * nh * L), gq = randn((size_t)hd * nh), gk = randn((size_t)hd * nh), cs, sn;
        rope_tables(co, hd, cs, sn);
        trellis::Model m = model(be, { { "gq", { { hd, nh }, gq } }, { "gk", { { hd, nh }, gk } } });
        Graph g("test-rope");
        ggml_context* c = g.c;
        T* tq = ggml_reshape_3d(c, g.input_f32((int64_t)hd * nh, L, q.data()), hd, nh, L);
        T* tk = ggml_reshape_3d(c, g.input_f32((int64_t)hd * nh, L, k.data()), hd, nh, L);
        T* tc = g.input_f32(hd / 2, L, cs.data()), * ts = g.input_f32(hd / 2, L, sn.data());
        T* rq = ggml_mul(c, ggml_rms_norm(c, rope(c, tq, tc, ts), 1e-12f), deinterleave_gamma(c, m.get("gq")));
        T* rk = ggml_mul(c, ggml_rms_norm(c, rope(c, tk, tc, ts), 1e-12f), deinterleave_gamma(c, m.get("gk")));
        // dots[h][i][j] = q_i · k_j per head
        T* d = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, rk, 0, 2, 1, 3)), ggml_cont(c, ggml_permute(c, rq, 0, 2, 1, 3)));
        g.outputs.push_back(d);
        std::vector<float> got = g.run(m)[0];
        // host: rotate pairs (2i, 2i+1) by the phase, normalise per head, times gamma (TRELLIS order: RoPE, then norm)
        auto host = [&](const std::vector<float>& x, const std::vector<float>& gm) {
            std::vector<float> o(x.size());
            for (int l = 0; l < L; ++l)
                for (int h = 0; h < nh; ++h) {
                    const float* p = &x[((size_t)l * nh + h) * hd];
                    float* r = &o[((size_t)l * nh + h) * hd];
                    for (int i = 0; i < hd / 2; ++i) {
                        const float cc = cs[l * hd / 2 + i], ss = sn[l * hd / 2 + i];
                        r[2 * i] = p[2 * i] * cc - p[2 * i + 1] * ss;
                        r[2 * i + 1] = p[2 * i + 1] * cc + p[2 * i] * ss;
                    }
                    double n2 = 0;
                    for (int i = 0; i < hd; ++i) n2 += (double)r[i] * r[i];
                    const float sc = std::sqrt((float)hd) / (float)std::sqrt(n2);
                    for (int i = 0; i < hd; ++i) r[i] *= sc * gm[h * hd + i];
                }
            return o;
        };
        const std::vector<float> hq = host(q, gq), hk = host(k, gk);
        std::vector<float> want((size_t)L * L * nh);
        for (int h = 0; h < nh; ++h)
            for (int i = 0; i < L; ++i)
                for (int j = 0; j < L; ++j) {
                    double s = 0;
                    for (int e = 0; e < hd; ++e) s += (double)hq[((size_t)i * nh + h) * hd + e] * hk[((size_t)j * nh + h) * hd + e];
                    want[((size_t)h * L + i) * L + j] = (float)s;
                }
        check("rope + rms gamma (q.k)", got, want, 2e-3f);
        drop(m);
    }

    // ---- attention with groups (windowed) vs host softmax attention
    {
        const int hd = 16, nh = 2, L = 40;
        std::vector<float> q = randn((size_t)hd * nh * L), k = randn((size_t)hd * nh * L), v = randn((size_t)hd * nh * L), grp(L);
        for (int i = 0; i < L; ++i) grp[i] = (float)(rng() % 4);
        trellis::Model m = model(be, { { "dummy", { { 1 }, { 0.f } } } });
        Graph g("test-attn");
        ggml_context* c = g.c;
        auto in3 = [&](std::vector<float>& x) { return ggml_reshape_3d(c, g.input_f32((int64_t)hd * nh, L, x.data()), hd, nh, L); };
        T* gg = g.input_f32(L, 0, grp.data());
        g.outputs.push_back(attention(c, in3(q), in3(k), in3(v), gg, gg));
        g.outputs.push_back(attention(c, in3(q), in3(k), in3(v)));
        auto res = g.run(m);
        std::vector<float> got = res[0], want((size_t)hd * nh * L), want_all(want.size());
        for (int pass = 0; pass < 2; ++pass)
        for (int h = 0; h < nh; ++h)
            for (int i = 0; i < L; ++i) {
                std::vector<double> w(L, 0.0);
                double mx = -1e300, sum = 0;
                for (int j = 0; j < L; ++j) {
                    if (pass == 0 && grp[j] != grp[i]) continue;
                    double s = 0;
                    for (int e = 0; e < hd; ++e) s += (double)q[((size_t)i * nh + h) * hd + e] * k[((size_t)j * nh + h) * hd + e];
                    w[j] = s / std::sqrt((double)hd);
                    mx = std::max(mx, w[j]);
                }
                for (int j = 0; j < L; ++j) if (pass == 1 || grp[j] == grp[i]) { w[j] = std::exp(w[j] - mx); sum += w[j]; } else w[j] = 0;
                for (int e = 0; e < hd; ++e) {
                    double s = 0;
                    for (int j = 0; j < L; ++j) s += w[j] / sum * v[((size_t)j * nh + h) * hd + e];
                    (pass ? want_all : want)[((size_t)i * nh + h) * hd + e] = (float)s;
                }
            }
        check("windowed attention", got, want, 1e-4f);
        check("full attention", res[1], want_all, 1e-4f);
        drop(m);
    }

    // ---- GroupNorm over [C, N] (torch semantics) with affine
    {
        const int C = 64, N = 37, G = 8;
        std::vector<float> x = randn((size_t)C * N), w = randn(C), b = randn(C);
        trellis::Model m = model(be, { { "gn.weight", { { C }, w } }, { "gn.bias", { { C }, b } } });
        Graph g("test-gn");
        g.outputs.push_back(group_norm(g.c, m, "gn", g.input_f32(C, N, x.data()), G, 1e-5f));
        std::vector<float> got = g.run(m)[0], want(x.size());
        const int cg = C / G;
        for (int gi = 0; gi < G; ++gi) {
            double s = 0, s2 = 0;
            for (int n = 0; n < N; ++n)
                for (int ch = gi * cg; ch < (gi + 1) * cg; ++ch) { const double v = x[(size_t)n * C + ch]; s += v; s2 += v * v; }
            const double cnt = (double)N * cg, mean = s / cnt, var = s2 / cnt - mean * mean;
            for (int n = 0; n < N; ++n)
                for (int ch = gi * cg; ch < (gi + 1) * cg; ++ch)
                    want[(size_t)n * C + ch] = (float)((x[(size_t)n * C + ch] - mean) / std::sqrt(var + 1e-5) * w[ch] + b[ch]);
        }
        check("group norm", got, want, 1e-4f);
        drop(m);
    }

    // ---- gather convolution (submanifold and stride 2) vs torch-style cross-correlation on a dense grid
    {
        const int R = 6, Ci = 3, Co = 4;
        std::vector<float> x = randn((size_t)Ci * R * R * R), W = randn((size_t)Co * 27 * Ci), bias = randn(Co);
        trellis::Model m = model(be, { { "cv.weight", { { Ci, 27, Co }, W } }, { "cv.bias", { { Co }, bias } } });
        const std::vector<int32_t> nd = nbr_dense(R), ns = nbr_dense_stride2(R);
        Graph g("test-conv");
        T* in = g.input_f32(Ci, (int64_t)R * R * R, x.data());
        g.outputs.push_back(gconv(g.c, m, "cv", in, g.input_i32((int64_t)nd.size(), nd.data()), (int64_t)R * R * R));
        g.outputs.push_back(gconv(g.c, m, "cv", in, g.input_i32((int64_t)ns.size(), ns.data()), (int64_t)(R / 2) * (R / 2) * (R / 2)));
        auto r = g.run(m);
        auto host = [&](int stride) {
            const int ro = R / stride;
            std::vector<float> o((size_t)Co * ro * ro * ro);
            for (int X = 0; X < ro; ++X) for (int Y = 0; Y < ro; ++Y) for (int Z = 0; Z < ro; ++Z)
                for (int co = 0; co < Co; ++co) {
                    double s = bias[co];
                    for (int kd = 0; kd < 3; ++kd) for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
                        const int a = stride * X + kd - 1, b = stride * Y + kh - 1, d = stride * Z + kw - 1;
                        if (a < 0 || b < 0 || d < 0 || a >= R || b >= R || d >= R) continue;
                        for (int ci = 0; ci < Ci; ++ci)   // torch weight [Co, Ci, kd, kh, kw] = ours [Co][tap][Ci]
                            s += (double)W[((size_t)co * 27 + kd * 9 + kh * 3 + kw) * Ci + ci] * x[(((size_t)a * R + b) * R + d) * Ci + ci];
                    }
                    o[(((size_t)X * ro + Y) * ro + Z) * Co + co] = (float)s;
                }
            return o;
        };
        check("conv 3x3x3", r[0], host(1), 1e-3f);
        check("conv 3x3x3 stride 2", r[1], host(2), 1e-3f);
        drop(m);
    }

    // ---- the group mask ops alone
    {
        const int L = 40;
        std::vector<float> grp(L);
        for (int i = 0; i < L; ++i) grp[i] = (float)(rng() % 4);
        trellis::Model m = model(be, { { "dummy", { { 1 }, { 0.f } } } });
        Graph g("test-mask");
        ggml_context* c = g.c;
        T* gq = ggml_reshape_2d(c, g.input_f32(L, 0, grp.data()), 1, L);
        T* gk = ggml_repeat(c, ggml_reshape_2d(c, g.input_f32(L, 0, grp.data()), L, 1), ggml_new_tensor_2d(c, GGML_TYPE_F32, L, L));
        T* d = ggml_sub(c, gk, gq);
        g.outputs.push_back(d);
        g.outputs.push_back(ggml_clamp(c, ggml_sqr(c, d), 0.0f, 1.0f));
        auto r = g.run(m);
        std::vector<float> wd(L * L), ws(L * L);
        for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) { wd[i * L + j] = grp[j] - grp[i]; ws[i * L + j] = grp[j] != grp[i]; }
        check("mask: broadcast sub", r[0], wd, 0);
        check("mask: clamp(sqr)", r[1], ws, 0);
        drop(m);
    }

    printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
    ggml_backend_free(be);
    return failures ? 1 : 0;
}
