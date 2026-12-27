// unimate.cpp op tests (docs/rig-and-moves.md#any-shape): each ggml building block against a plain loop, on the CPU and (with
// --vk) on Vulkan. No weights needed. Exit code 0 when every check passes.
#include "unimate_net.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace unimate;

static int failures = 0;

static void check(const char* what, const std::vector<float>& got, const std::vector<float>& want, float tol) {
    float worst = 0;
    for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
    const bool ok = got.size() == want.size() && worst <= tol;
    std::printf("%-44s %s  (max diff %.2e)\n", what, ok ? "ok" : "FAIL", worst);
    if (!ok) ++failures;
}

static std::vector<float> rnd(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

int main(int argc, char** argv) {
    const bool vk = argc > 1 && std::strcmp(argv[1], "--vk") == 0;
    Backend be(!vk);
    std::printf("backend: %s\n", be.gpu ? "vulkan" : "cpu");

    // T5 relative buckets (HF's _relative_position_bucket, bidirectional, 32 buckets, max distance 128).
    {
        const int rel[] = { 0, -1, 1, -7, -8, -12, -128, 200, 3 };
        const int want[] = { 0, 1, 17, 7, 8, 9, 15, 31, 19 };
        std::vector<float> g, w;
        for (int i = 0; i < 9; ++i) { g.push_back((float)t5_bucket(rel[i])); w.push_back((float)want[i]); }
        check("t5 relative buckets", g, w, 0);
    }

    // the pieces: a plain f32 matmul and a softmax
    {
        const int K = 64, M = 70, N = 61;
        auto a = rnd((size_t)K * M, 11), b = rnd((size_t)K * N, 12);
        Graph G;
        T* ta = G.input_f32({ K, M }, a.data());
        T* tb = G.input_f32({ K, N }, b.data());
        G.outputs.push_back(mm(G.c, ta, tb));
        G.outputs.push_back(ggml_soft_max(G.c, mm(G.c, ta, tb)));
        auto got = G.run(be);
        std::vector<float> mm((size_t)M * N), sm((size_t)M * N);
        for (int n = 0; n < N; ++n) {
            double mx = -1e30, sum = 0;
            for (int m = 0; m < M; ++m) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += (double)a[(size_t)m * K + k] * b[(size_t)n * K + k];
                mm[(size_t)n * M + m] = (float)s;
                mx = std::max(mx, s);
            }
            for (int m = 0; m < M; ++m) sum += std::exp(mm[(size_t)n * M + m] - mx);
            for (int m = 0; m < M; ++m) sm[(size_t)n * M + m] = (float)(std::exp(mm[(size_t)n * M + m] - mx) / sum);
        }
        check("mul_mat f32 (64 x 70 x 61)", got[0], mm, 1e-4f);
        check("soft_max", got[1], sm, 5e-6f);
    }

    // attention with a per-head bias: q [hd, nh, Lq, B], k/v [hd, nh, Lk, B], bias [Lk, Lq, nh, 1]
    {
        const int hd = 8, nh = 3, Lq = 5, Lk = 7, B = 2;
        auto q = rnd((size_t)hd * nh * Lq * B, 1), k = rnd((size_t)hd * nh * Lk * B, 2), v = rnd((size_t)hd * nh * Lk * B, 3);
        auto bias = rnd((size_t)Lk * Lq * nh, 4);
        Graph G;
        T* tq = G.input_f32({ hd, nh, Lq, B }, q.data());
        T* tk = G.input_f32({ hd, nh, Lk, B }, k.data());
        T* tv = G.input_f32({ hd, nh, Lk, B }, v.data());
        T* tb = G.input_f32({ Lk, Lq, nh, 1 }, bias.data());
        G.outputs.push_back(attention(G.c, tq, tk, tv, 0.3f, tb));
        auto got = G.run(be)[0];
        std::vector<float> want((size_t)hd * nh * Lq * B);
        auto at = [&](const std::vector<float>& t, int L, int d, int h, int i, int b) { return t[(((size_t)b * L + i) * nh + h) * hd + d]; };
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < nh; ++h)
                for (int i = 0; i < Lq; ++i) {
                    std::vector<double> s(Lk);
                    double mx = -1e30, sum = 0;
                    for (int j = 0; j < Lk; ++j) {
                        double dot = 0;
                        for (int d = 0; d < hd; ++d) dot += at(q, Lq, d, h, i, b) * at(k, Lk, d, h, j, b);
                        s[j] = dot * 0.3 + bias[((size_t)h * Lq + i) * Lk + j];
                        mx = std::max(mx, s[j]);
                    }
                    for (auto& x : s) { x = std::exp(x - mx); sum += x; }
                    for (int d = 0; d < hd; ++d) {
                        double o = 0;
                        for (int j = 0; j < Lk; ++j) o += s[j] / sum * at(v, Lk, d, h, j, b);
                        want[(((size_t)b * Lq + i) * nh + h) * hd + d] = (float)o;
                    }
                }
        check("attention + bias", got, want, 2e-5f);
    }

    // temporal RoPE: ggml's NeoX rope with base 200 == upstream's RopeND (rotate_half, freqs cat([f, f]))
    {
        const int hd = 64, nh = 2, L = 61, B = 3;
        auto x = rnd((size_t)hd * nh * L * B, 5);
        std::vector<int32_t> pos(L);
        for (int i = 0; i < L; ++i) pos[i] = i;
        Graph G;
        T* tx = G.input_f32({ hd, nh, L, B }, x.data());
        T* tp = G.input_i32(L, pos.data());
        G.outputs.push_back(ggml_rope_ext(G.c, tx, tp, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 200.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
        auto got = G.run(be)[0];
        std::vector<float> want(x.size());
        for (int b = 0; b < B; ++b)
            for (int l = 0; l < L; ++l)
                for (int h = 0; h < nh; ++h) {
                    const float* src = &x[(((size_t)b * L + l) * nh + h) * hd];
                    float* dst = &want[(((size_t)b * L + l) * nh + h) * hd];
                    for (int d = 0; d < hd; ++d) {
                        const int i = d % (hd / 2);
                        const double f = 1.0 / std::pow(200.0, (2.0 * i) / hd), a = l * f;
                        const double rot = d < hd / 2 ? -src[d + hd / 2] : src[d - hd / 2];
                        dst[d] = (float)(src[d] * std::cos(a) + rot * std::sin(a));
                    }
                }
        check("temporal rope (neox, base 200)", got, want, 2e-5f);
    }

    // gelu (tanh approximation) from exact ops
    {
        auto x = rnd(1000, 6, 3.0f);
        Graph G;
        T* tx = G.input_f32({ 1000 }, x.data());
        G.outputs.push_back(gelu_tanh(G.c, tx));
        auto got = G.run(be)[0];
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const double v = x[i];
            want[i] = (float)(0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))));
        }
        check("gelu (tanh)", got, want, 2e-6f);
    }

    // timestep frequencies: [cos | sin] of t · 10000^(−i/128)
    {
        auto f = timestep_freq(0.37f);
        check("timestep frequencies", { f[0], f[128], f[1], f[255] },
              { 1.0f * std::cos(0.37f), std::sin(0.37f), std::cos(0.37f * std::exp(-std::log(10000.0f) / 128)),
                std::sin(0.37f * std::exp(-std::log(10000.0f) * 127 / 128)) }, 1e-6f);
    }

    std::printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
