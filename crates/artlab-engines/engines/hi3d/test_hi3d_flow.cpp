// hi3d-test-flow: runs Hi3D's flow transformer on a sphere shell of voxels with random noise and random image
// tokens. Checks that the graph builds and runs, measures its speed, and (with two backends) that the GPU agrees
// with ggml's CPU backend. It does NOT check against PyTorch (docs/model-and-refine.md#hi3d: no reference dumps by decision).
//
// usage: hi3d-test-flow <transformer.gguf> [grid=64] [radius=0.4] [forwards=2] [gpu=0] [--compare-cpu]
//   grid: the pass's structure grid (64 / 128 / 192); radius: shell radius as a share of the grid.
//   --compare-cpu: also run one forward on the CPU backend (small grids only) and print the difference.
#include "hi3d_flow.h"
#include "trellis_model.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace trellis { extern bool g_no_fa; }

static void stats(const char* tag, const std::vector<float>& v) {
    double s = 0, s2 = 0; size_t bad = 0;
    for (float x : v) { if (!std::isfinite(x)) { bad++; continue; } s += x; s2 += (double)x * x; }
    const double n = (double)v.size() - bad;
    printf("%s: mean %.4f  rms %.4f  nonfinite %zu/%zu\n", tag, s / n, std::sqrt(s2 / n), bad, v.size());
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <transformer.gguf> [grid] [radius] [forwards] [gpu] [--compare-cpu]\n", argv[0]); return 2; }
    std::vector<std::string> pos;
    bool cmp = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--compare-cpu")) cmp = true; else pos.push_back(argv[i]);
    }
    const int G = pos.size() > 1 ? atoi(pos[1].c_str()) : 64;
    const float rad = pos.size() > 2 ? (float)atof(pos[2].c_str()) : 0.4f;
    const int n_fwd = pos.size() > 3 ? atoi(pos[3].c_str()) : 2;
    const int gpu = pos.size() > 4 ? atoi(pos[4].c_str()) : 0;
    trellis::g_no_fa = true;
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::array<int, 3>> coords;
    const float r = rad * G, c0 = G / 2.0f;
    for (int x = 0; x < G; ++x)
        for (int y = 0; y < G; ++y)
            for (int z = 0; z < G; ++z) {
                const float d = std::sqrt((x + .5f - c0) * (x + .5f - c0) + (y + .5f - c0) * (y + .5f - c0) + (z + .5f - c0) * (z + .5f - c0));
                if (std::fabs(d - r) < 0.87f) coords.push_back({ x, y, z });
            }
    const int Lc = 2917;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(32 * coords.size()), cond((size_t)2048 * Lc);
    for (auto& v : x) v = nd(rng);
    // like the conditioner: L2-normalised DINO tokens ++ one L2-normalised CLIP vector broadcast
    std::vector<float> clip(1024);
    for (auto& v : clip) v = nd(rng);
    auto l2 = [](float* p, int n) { double s = 0; for (int i = 0; i < n; ++i) s += p[i] * p[i]; for (int i = 0; i < n; ++i) p[i] /= std::sqrt(s); };
    l2(clip.data(), 1024);
    for (int t = 0; t < Lc; ++t) {
        float* row = &cond[(size_t)t * 2048];
        for (int i = 0; i < 1024; ++i) row[i] = nd(rng);
        l2(row, 1024);
        std::copy(clip.begin(), clip.end(), row + 1024);
    }

    trellis::Model m = trellis::Model::load(pos[0], gpu);
    printf("hi3d-test-flow: %s, grid %d, %zu voxels\n", pos[0].c_str(), G, coords.size());
    const auto tb = std::chrono::steady_clock::now();
    hi3d::Flow flow(m, coords, Lc);
    printf("graph: %d transformer tokens, activations %.0f MB, built in %.1fs\n", flow.Nc(), flow.alloc_bytes() / 1048576.0,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count());
    std::vector<float> out;
    for (int i = 0; i < n_fwd; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        out = flow.forward(x, 1000.0f, cond.data());
        printf("forward #%d %.2fs  ", i, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        stats("velocity", out);
    }
    stats("input noise", x);
    {   // flow matching at t = 1: v = noise - x0, so v should track the input noise (corr ~ 1/sqrt(1 + var x0))
        double sxy = 0, sxx = 0, syy = 0;
        for (size_t i = 0; i < x.size(); ++i) { sxy += (double)x[i] * out[i]; sxx += (double)x[i] * x[i]; syy += (double)out[i] * out[i]; }
        printf("corr(velocity, noise) at t=1: %.3f\n", sxy / std::sqrt(sxx * syy));
    }
    if (cmp) {
        trellis::Model mc = trellis::Model::load(pos[0], -1);
        hi3d::Flow fc(mc, coords, Lc);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> oc = fc.forward(x, 1000.0f, cond.data());
        double d2 = 0, r2 = 0, mx = 0;
        for (size_t i = 0; i < oc.size(); ++i) {
            const double d = (double)out[i] - oc[i];
            d2 += d * d; r2 += (double)oc[i] * oc[i]; mx = std::max(mx, std::fabs(d));
        }
        printf("cpu forward %.1fs: relative rms difference %.2e, max |d| %.3e\n",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), std::sqrt(d2 / r2), mx);
        mc.free();
    }
    m.free();
    return 0;
}
