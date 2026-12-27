// d3v3 engine: VecShape (see vecshape.h). Apache-2.0; ports DreamTechAI/VecShape (MIT) and follows transformers'
// Dinov2Model (Apache-2.0).
#include "vecshape.h"
#include "d3v3_image.h"

#include "d3v3_nn.h"
#include "trellis_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace vecshape {
using namespace d3v3;

namespace {

constexpr int kWidth = 3072, kHeads = 24, kHD = 128, kLatent = 64, kCtx = 1024;
constexpr int kDecW = 1536, kDecHeads = 24, kDecHD = 64, kDecBlocks = 20;
constexpr float kEps = 1e-6f, kLatentScale = 0.76f;

// ------------------------------------------------------------------------------------------------ pixels

} // namespace

std::vector<float> prepare_pixels(const uint8_t* rgba, int w, int h, int S, bool bgr) {
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    size_t count = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (rgba[((size_t)y * w + x) * 4 + 3]) {
                ++count;
                x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
            }
    if (count < 0.001 * (double)w * h) { x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1; }
    const int cw = x1 + 1 - x0, ch = y1 + 1 - y0, side = std::max(cw, ch);
    const int ox = (side - cw) / 2, oy = (side - ch) / 2;
    std::vector<double> sq((size_t)side * side * 3, 255.0);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint8_t* p = rgba + ((size_t)(y0 + y) * w + x0 + x) * 4;
            const double a = p[3] / 255.0;
            for (int c = 0; c < 3; ++c)   // (255 (1 - a) + p a).astype(uint8): truncated
                sq[((size_t)(oy + y) * side + ox + x) * 3 + c] = std::floor(255.0 * (1.0 - a) + p[c] * a);
        }
    const std::vector<double> c1024 = resample(sq, side, side, 3, 1024, 1024, Filter::triangle, true);
    std::vector<double> unit(c1024.size());
    for (size_t i = 0; i < unit.size(); ++i) unit[i] = c1024[i] / 255.0;
    const std::vector<double> rs = resample(unit, 1024, 1024, 3, S, S, Filter::triangle, false);
    const double mean[3] = { 0.485, 0.456, 0.406 }, stdv[3] = { 0.229, 0.224, 0.225 };
    std::vector<float> chw((size_t)3 * S * S);
    for (int c = 0; c < 3; ++c) {
        const int src = bgr ? 2 - c : c;
        for (int i = 0; i < S * S; ++i) chw[(size_t)c * S * S + i] = (float)((rs[(size_t)i * 3 + src] - mean[c]) / stdv[c]);
    }
    return chw;
}

// ------------------------------------------------------------------------------------------------ DINOv2

std::vector<float> dinov2_encode(const Model& m, const std::vector<float>& chw, int S) {
    if (S % 14) throw std::invalid_argument("dinov2: size must be a multiple of 14");
    const int G = S / 14, NP = G * G, N = NP + 1;
    const int64_t npos = m.get("embeddings.position_embeddings")->ne[1];
    if (npos != N) throw std::invalid_argument("dinov2: only the native 518² grid is supported here");
    auto out = run_graph(m, "vecshape-dinov2", [&](ggml_context* c, Inputs& in) -> std::vector<T*> {
        T* img = in.f32(c, chw.data(), S, S, 3, 1);
        T* pe = ggml_conv_2d(c, m.get("embeddings.patch_embeddings.projection.weight"), img, 14, 14, 0, 0, 1, 1);
        pe = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3)), 1024, NP);
        pe = ggml_add(c, pe, m.get("embeddings.patch_embeddings.projection.bias"));
        T* x = ggml_concat(c, ggml_reshape_2d(c, m.get("embeddings.cls_token"), 1024, 1), pe, 1);
        x = ggml_add(c, x, ggml_reshape_2d(c, m.get("embeddings.position_embeddings"), 1024, N));
        for (int i = 0; i < 24; ++i) {
            const std::string b = "encoder.layer." + std::to_string(i), a = b + ".attention.attention";
            T* y = layernorm(c, x, 1e-6f, m.get(b + ".norm1.weight"), m.get(b + ".norm1.bias"));
            auto heads = [&](T* t) { return ggml_reshape_3d(c, t, 64, 16, N); };
            y = attention(c, heads(lin(c, m, a + ".query", y)), heads(lin(c, m, a + ".key", y)), heads(lin(c, m, a + ".value", y)));
            y = lin(c, m, b + ".attention.output.dense", y);
            x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale1.lambda1")));
            y = layernorm(c, x, 1e-6f, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
            y = lin(c, m, b + ".mlp.fc2", gelu(c, lin(c, m, b + ".mlp.fc1", y)));
            x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale2.lambda1")));
        }
        return { layernorm(c, x, 1e-6f, m.get("layernorm.weight"), m.get("layernorm.bias")) };
    });
    return out[0];
}

// ------------------------------------------------------------------------------------------------ DiT

namespace {

// Columns [c0, c0 + n) of a 2-D tensor, contiguous.
T* cols(ggml_context* c, T* x, int64_t c0, int64_t n) {
    return ggml_cont(c, ggml_view_2d(c, x, x->ne[0], n, x->nb[1], c0 * x->nb[1]));
}
// Rows [r0, r0 + n) of a 2-D tensor (a strided view).
T* rows(ggml_context* c, T* x, int64_t r0, int64_t n) {
    return ggml_view_2d(c, x, n, x->ne[1], x->nb[1], r0 * ggml_element_size(x));
}

// One forward of VecSetDiT for [cond, uncond] on the same latents. x [64, L], tf [3072] (sin|cos of t), cond [1024, M]
// -> velocity [64, 2L] (cond half first).
T* dit_graph(ggml_context* c, const Model& m, T* x, T* tf, T* cond) {
    const int64_t L = x->ne[1], n = L + 1;
    int depth = 0;
    while (m.has("layers." + std::to_string(depth) + ".norm0.weight")) ++depth;
    const int mid = depth / 2;
    T* t = lin(c, m, "t_embedder.mlp.2", gelu(c, lin(c, m, "t_embedder.mlp.0", tf)));   // [3072, 1]
    T* tok = ggml_concat(c, ggml_reshape_2d(c, t, kWidth, 1), lin(c, m, "x_embedder", x), 1);   // [3072, n]
    T* X = ggml_concat(c, tok, tok, 1);                                                         // [3072, 2n]
    std::vector<T*> skips;
    for (int i = 0; i < depth; ++i) {
        const std::string b = "layers." + std::to_string(i);
        if (i > mid) {
            T* s = skips.back();
            skips.pop_back();
            X = lin(c, m, b + ".skip_linear", ggml_concat(c, s, X, 0));
            X = layernorm(c, X, kEps, m.get(b + ".skip_norm.weight"), m.get(b + ".skip_norm.bias"));
        }
        // self-attention, per half
        {
            T* h = layernorm(c, X, kEps, m.get(b + ".norm0.weight"), m.get(b + ".norm0.bias"));
            T* qkv = ggml_mul_mat(c, m.get(b + ".self_attn.qkv.weight"), h);   // [9216, 2n]
            T* att = nullptr;
            for (int half = 0; half < 2; ++half) {
                T* p = cols(c, qkv, half * n, n);
                T* q = head_norm(c, rows(c, p, 0, kWidth), kHD, kHeads, kEps, m.get(b + ".self_attn.query_norm.weight"), nullptr);
                T* k = head_norm(c, rows(c, p, kWidth, kWidth), kHD, kHeads, kEps, m.get(b + ".self_attn.key_norm.weight"), nullptr);
                T* v = ggml_reshape_3d(c, ggml_cont(c, rows(c, p, 2 * kWidth, kWidth)), kHD, kHeads, n);
                T* a = attention(c, q, k, v);
                att = att ? ggml_concat(c, att, a, 1) : a;
            }
            X = ggml_add(c, X, lin(c, m, b + ".self_attn.output", att));
        }
        // cross-attention: cond half attends the picture; the uncond half's all-zero context gives k = v = 0, so its
        // output is exactly the output projection's bias.
        {
            T* h = layernorm(c, cols(c, X, 0, n), kEps, m.get(b + ".norm1.weight"), m.get(b + ".norm1.bias"));
            T* q = head_norm(c, lin(c, m, b + ".cross_attn.query", h), kHD, kHeads, kEps, m.get(b + ".cross_attn.query_norm.weight"), nullptr);
            T* kv = ggml_mul_mat(c, m.get(b + ".cross_attn.kv.weight"), cond);   // [6144, M]
            const int64_t M = cond->ne[1];
            T* k = head_norm(c, rows(c, kv, 0, kWidth), kHD, kHeads, kEps, m.get(b + ".cross_attn.key_norm.weight"), nullptr);
            T* v = ggml_reshape_3d(c, ggml_cont(c, rows(c, kv, kWidth, kWidth)), kHD, kHeads, M);
            T* oc = lin(c, m, b + ".cross_attn.output", attention(c, q, k, v));    // [3072, n]
            T* ou = ggml_repeat(c, m.get(b + ".cross_attn.output.bias"), oc);
            X = ggml_add(c, X, ggml_concat(c, oc, ou, 1));
        }
        T* h = layernorm(c, X, kEps, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
        X = ggml_add(c, X, lin(c, m, b + ".ff.2", gelu(c, lin(c, m, b + ".ff.0", h))));
        if (i < mid) skips.push_back(X);
    }
    T* out = lin(c, m, "out_proj", layernorm(c, X, kEps, m.get("output_norm.weight"), m.get("output_norm.bias")));   // [64, 2n]
    T* vc = ggml_cont(c, ggml_view_2d(c, out, kLatent, L, out->nb[1], 1 * out->nb[1]));
    T* vu = ggml_cont(c, ggml_view_2d(c, out, kLatent, L, out->nb[1], (n + 1) * out->nb[1]));
    return ggml_concat(c, vc, vu, 1);
}

} // namespace

std::vector<float> sample(const Model& dit, const std::vector<float>& cond, int ncond, const Options& o) {
    const int L = o.latents;
    std::vector<float> x = randn((size_t)L * kLatent, o.seed);
    std::vector<float> tf(kWidth, 0.0f);
    Graph g(dit, "vecshape-dit", [&](ggml_context* c, Inputs& in) -> std::vector<T*> {
        T* xi = in.f32(c, x.data(), kLatent, L);
        T* ti = in.f32(c, tf.data(), kWidth);
        T* ci = in.f32(c, cond.data(), kCtx, ncond);
        return { dit_graph(c, dit, xi, ti, ci) };
    });
    printf("      [vecshape] DiT graph: activations %.0f MB\n", g.activations() / 1048576.0);
    // sigmas = linspace(0, 1, steps); the last step has dt = 0 and is skipped.
    const int steps = o.steps;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i + 1 < steps; ++i) {
        const double s = (double)i / (steps - 1), dt = (double)(i + 1) / (steps - 1) - s;
        tf = timestep_embedding((float)s, kWidth);
        auto v = g.run({ x.data(), tf.data(), nullptr })[0];
        const size_t half = (size_t)L * kLatent;
        for (size_t j = 0; j < half; ++j) {
            const float vel = v[half + j] + o.cfg * (v[j] - v[half + j]);
            x[j] = (float)(x[j] + dt * vel);
        }
        progress("vecshape-sample", i + 1, steps - 1);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("      [vecshape] sampled %d steps in %.1f s\n", steps - 1, dt);
    return x;
}

// ------------------------------------------------------------------------------------------------ decoder

std::vector<float> decode_features(const Model& dec, const std::vector<float>& latents, int n) {
    std::vector<float> z(latents.size());
    for (size_t i = 0; i < z.size(); ++i) z[i] = latents[i] / kLatentScale;
    auto out = run_graph(dec, "vecshape-decoder", [&](ggml_context* c, Inputs& in) -> std::vector<T*> {
        T* x = lin(c, dec, "x_embedder", in.f32(c, z.data(), kLatent, n));   // [1536, n]
        for (int i = 0; i < kDecBlocks; ++i) {
            const std::string b = "transformer." + std::to_string(i);
            T* h = layernorm(c, x, kEps, dec.get(b + ".attention_norm.weight"), dec.get(b + ".attention_norm.bias"));
            T* p = ggml_mul_mat(c, dec.get(b + ".packed.weight"), h);   // [4608, n], rows [Q | K | V]
            T* q = head_norm(c, rows(c, p, 0, kDecW), kDecHD, kDecHeads, kEps, dec.get(b + ".query_norm.weight"), dec.get(b + ".query_norm.bias"));
            T* k = head_norm(c, rows(c, p, kDecW, kDecW), kDecHD, kDecHeads, kEps, dec.get(b + ".key_norm.weight"), dec.get(b + ".key_norm.bias"));
            T* v = ggml_reshape_3d(c, ggml_cont(c, rows(c, p, 2 * kDecW, kDecW)), kDecHD, kDecHeads, n);
            x = ggml_add(c, x, lin(c, dec, b + ".output", attention(c, q, k, v)));
            h = layernorm(c, x, kEps, dec.get(b + ".ff_norm.weight"), dec.get(b + ".ff_norm.bias"));
            x = ggml_add(c, x, lin(c, dec, b + ".ff.2", gelu(c, lin(c, dec, b + ".ff.0", h))));
        }
        return { x };
    });
    return out[0];
}

namespace {

T* field_graph(ggml_context* c, const Model& d, T* fourier, T* feats) {
    const int64_t B = fourier->ne[1], n = feats->ne[1];
    T* f = lin(c, d, "field.coordinate_input", fourier);   // [1536, B]
    T* q = lin(c, d, "field.query", layernorm(c, f, kEps, d.get("field.coordinate_norm.weight"), d.get("field.coordinate_norm.bias")));
    q = head_norm(c, q, kDecHD, kDecHeads, kEps, d.get("field.query_norm.weight"), d.get("field.query_norm.bias"));
    T* kv = ggml_mul_mat(c, d.get("field.key_value.weight"), layernorm(c, feats, kEps, d.get("field.norm0.weight"), d.get("field.norm0.bias")));
    T* k = head_norm(c, rows(c, kv, 0, kDecW), kDecHD, kDecHeads, kEps, d.get("field.key_norm.weight"), d.get("field.key_norm.bias"));
    T* v = ggml_reshape_3d(c, ggml_cont(c, rows(c, kv, kDecW, kDecW)), kDecHD, kDecHeads, n);
    f = ggml_add(c, f, lin(c, d, "field.output", attention(c, q, k, v, 0.0f, 192ll << 20)));
    T* h = layernorm(c, f, kEps, d.get("field.norm1.weight"), d.get("field.norm1.bias"));
    f = ggml_add(c, f, lin(c, d, "field.ff.2", gelu(c, lin(c, d, "field.ff.0", h))));
    f = layernorm(c, f, 1e-5f, d.get("field.outlayer.0.weight"), d.get("field.outlayer.0.bias"));
    (void)B;
    return lin(c, d, "field.outlayer.1", f);   // [1, B]
}

// FourierEmbedder(num_freqs=8, logspace, include_input, no pi): [x, y, z, sin(x·2^k, y·2^k, z·2^k), cos(…)].
void fourier(const float* p, float* out) {
    for (int a = 0; a < 3; ++a) out[a] = p[a];
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 8; ++k) {
            const float ang = p[a] * (float)(1 << k);
            out[3 + a * 8 + k] = std::sin(ang);
            out[27 + a * 8 + k] = std::cos(ang);
        }
}

} // namespace

std::vector<float> field(const Model& dec, const std::vector<float>& features, int n, const std::vector<float>& xyz, int batch) {
    const size_t P = xyz.size() / 3;
    std::vector<float> four((size_t)51 * batch, 0.0f);
    Graph g(dec, "vecshape-field", [&](ggml_context* c, Inputs& in) -> std::vector<T*> {
        T* fi = in.f32(c, four.data(), 51, batch);
        T* si = in.f32(c, features.data(), kDecW, n);
        return { field_graph(c, dec, fi, si) };
    });
    std::vector<float> out(P);
    bool first = true;
    for (size_t p0 = 0; p0 < P; p0 += batch) {
        const size_t m = std::min<size_t>(batch, P - p0);
        std::fill(four.begin(), four.end(), 0.0f);
        for (size_t i = 0; i < m; ++i) fourier(&xyz[(p0 + i) * 3], &four[i * 51]);
        auto r = g.run({ four.data(), first ? nullptr : features.data() })[0];
        first = false;
        for (size_t i = 0; i < m; ++i) out[p0 + i] = std::tanh(r[i]);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ grid

std::vector<float> sample_grid(const Model& dec, const std::vector<float>& features, int n, const Options& o, int& side) {
    // The coarse lattice: halve the resolution while it stays >= 63 (512 -> 64), four tiles per axis.
    int coarse = o.resolution, depth = 0;
    while (coarse / 2 >= 63) { coarse /= 2; ++depth; }
    int s = 4 * (int)std::lround(coarse / 4.0);
    const float b = o.bounds;
    auto pos = [&](int i, int sd) { return -b + (float)i * (2.0f * b / (float)(sd - 1)); };
    std::vector<float> xyz;
    xyz.reserve((size_t)s * s * s * 3);
    for (int x = 0; x < s; ++x)
        for (int y = 0; y < s; ++y)
            for (int z = 0; z < s; ++z) xyz.insert(xyz.end(), { pos(x, s), pos(y, s), pos(z, s) });
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> grid = field(dec, features, n, xyz, o.query_batch);
    printf("      [vecshape] lattice %d: %zu points, %.1f s\n", s, grid.size(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    progress("vecshape-grid", 1, depth + 1);
    for (int level = 0; level < depth; ++level) {
        const int S = 2 * s - 1;
        auto at = [](int x, int y, int z, int sd) { return ((size_t)x * sd + y) * sd + z; };
        // near: inside the band, or on either side of a sign change; then dilated by one coarse point.
        std::vector<uint8_t> near(grid.size(), 0);
        for (int x = 0; x < s; ++x)
            for (int y = 0; y < s; ++y)
                for (int z = 0; z < s; ++z) {
                    const size_t i = at(x, y, z, s);
                    if (std::abs(grid[i]) < o.band) near[i] = 1;
                    const bool neg = grid[i] < 0;
                    if (x + 1 < s && (grid[at(x + 1, y, z, s)] < 0) != neg) near[i] = near[at(x + 1, y, z, s)] = 1;
                    if (y + 1 < s && (grid[at(x, y + 1, z, s)] < 0) != neg) near[i] = near[at(x, y + 1, z, s)] = 1;
                    if (z + 1 < s && (grid[at(x, y, z + 1, s)] < 0) != neg) near[i] = near[at(x, y, z + 1, s)] = 1;
                }
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<uint8_t> d = near;
            for (int x = 0; x < s; ++x)
                for (int y = 0; y < s; ++y)
                    for (int z = 0; z < s; ++z) {
                        if (!near[at(x, y, z, s)]) continue;
                        int c[3] = { x, y, z };
                        for (int dlt : { -1, 1 }) {
                            int e[3] = { c[0], c[1], c[2] };
                            e[axis] += dlt;
                            if (e[axis] >= 0 && e[axis] < s) d[at(e[0], e[1], e[2], s)] = 1;
                        }
                    }
            near.swap(d);
        }
        // the finer lattice: points whose coarse neighbours are near get evaluated, the rest copy the coarse value.
        std::vector<float> fine((size_t)S * S * S);
        std::vector<size_t> todo;
        xyz.clear();
        for (int x = 0; x < S; ++x)
            for (int y = 0; y < S; ++y)
                for (int z = 0; z < S; ++z) {
                    const int xs[2] = { x / 2, (x + 1) / 2 }, ys[2] = { y / 2, (y + 1) / 2 }, zs[2] = { z / 2, (z + 1) / 2 };
                    bool hit = false;
                    for (int i = 0; i < 2 && !hit; ++i)
                        for (int j = 0; j < 2 && !hit; ++j)
                            for (int k = 0; k < 2 && !hit; ++k) hit = near[at(xs[i], ys[j], zs[k], s)];
                    const size_t fi = at(x, y, z, S);
                    if (hit) {
                        todo.push_back(fi);
                        xyz.insert(xyz.end(), { pos(x, S), pos(y, S), pos(z, S) });
                    } else {
                        fine[fi] = grid[at(x / 2, y / 2, z / 2, s)];
                    }
                }
        t0 = std::chrono::steady_clock::now();
        std::vector<float> vals = field(dec, features, n, xyz, o.query_batch);
        for (size_t i = 0; i < todo.size(); ++i) fine[todo[i]] = vals[i];
        printf("      [vecshape] lattice %d: %zu of %zu points evaluated, %.1f s\n", S, todo.size(), fine.size(),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        grid.swap(fine);
        s = S;
        progress("vecshape-grid", level + 2, depth + 1);
    }
    side = s;
    return grid;
}

Mesh extract(const std::vector<float>& grid, int side, const Options& o) {
    Mesh m = marching_cubes_dense(grid.data(), side, side, side);
    const float scale = 2.0f * o.bounds / (float)(o.resolution + 1);
    for (auto& v : m.v) v = v * scale - o.bounds;
    if (signed_volume(m) < 0)   // inside is where the field is positive: turn the faces outwards
        for (size_t t = 0; t < m.nf(); ++t) std::swap(m.f[t * 3 + 1], m.f[t * 3 + 2]);
    return m;
}

} // namespace vecshape
