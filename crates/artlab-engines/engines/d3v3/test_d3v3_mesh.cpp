// d3v3 engine: marching-cubes checks (dense and sparse). Apache-2.0.
#include "d3v3_mesh.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace d3v3;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s: ", #c); printf(__VA_ARGS__); printf("\n"); ++fails; } } while (0)

int main() {
    const auto& mc = mc_cases();
    size_t tris = 0;
    for (auto& t : mc.tris) tris += t.size();
    CHECK(mc.tris[0].empty() && mc.tris[255].empty(), "empty cases");
    printf("cases: %zu triangles over 256 cases\n", tris);

    // a sphere of radius 10 in a 32³ grid, inside negative
    const int n = 32;
    std::vector<float> vol(n * n * n);
    for (int x = 0; x < n; ++x)
        for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z)
                vol[(x * n + y) * n + z] = std::sqrt((x - 15.5f) * (x - 15.5f) + (y - 15.3f) * (y - 15.3f) + (z - 15.7f) * (z - 15.7f)) - 10.0f;
    Mesh m = marching_cubes_dense(vol.data(), n, n, n);
    Health h = health(m);
    const double v = signed_volume(m), want = 4.0 / 3.0 * M_PI * 1000.0;
    printf("sphere: %zu v %zu f, open %zu, non-manifold %zu, parts %zu, volume %.1f (want %.1f)\n", m.nv(), m.nf(), h.open, h.nonmanifold, h.components, v, want);
    CHECK(h.open == 0 && h.nonmanifold == 0 && h.components == 1, "sphere closed");
    CHECK(std::abs(v - want) / want < 0.02, "sphere volume %.1f", v);

    // random noise: every ambiguous face occurs; the surface must stay crack-free away from the grid's border
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto& x : vol) x = u(rng);
    for (int x = 0; x < n; ++x)
        for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z)
                if (x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1) vol[(x * n + y) * n + z] = 1.0f;
    m = marching_cubes_dense(vol.data(), n, n, n);
    h = health(m);
    printf("noise: %zu faces, open %zu, non-manifold %zu, parts %zu\n", m.nf(), h.open, h.nonmanifold, h.components);
    CHECK(h.open == 0, "noise closed");
    CHECK(h.nonmanifold == 0, "noise manifold");

    // sparse: the sphere from keys covering every sample equals the dense result
    std::vector<int64_t> keys;
    std::vector<float> val;
    for (int x = 0; x < n; ++x)
        for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z) {
                keys.push_back(((int64_t)x * n + y) * n + z);
                val.push_back(std::sqrt((x - 15.5f) * (x - 15.5f) + (y - 15.3f) * (y - 15.3f) + (z - 15.7f) * (z - 15.7f)) - 10.0f);
            }
    Mesh s = marching_cubes_sparse(keys, val, n);
    Mesh d = marching_cubes_dense(val.data(), n, n, n);
    CHECK(s.nf() == d.nf() && s.nv() == d.nv(), "sparse %zu/%zu vs dense %zu/%zu", s.nv(), s.nf(), d.nv(), d.nf());
    CHECK(std::abs(signed_volume(s) - signed_volume(d)) < 1e-3, "sparse volume");
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
