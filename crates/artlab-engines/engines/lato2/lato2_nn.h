// lato2.cpp — layers shared by LATO.2's networks (docs/game-ready.md#triangles-with-lato2): a reusable graph runner, linear / norms / attention
// / 3D RoPE / gather convolution. Apache-2.0; ports LATO.2 (MIT, github.com/LoHhhha/LATO.2 at 650b48f), which builds
// on TRELLIS (MIT). Feature tensors are channel-major: ggml [C, N].
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_gallocr;

namespace trellis { struct Model; }

namespace lato2 {
using T = ggml_tensor;
using trellis::Model;
using Coord = std::array<int, 3>;

// One graph, built once and run any number of times with new input data (the flow samplers run the same graph at
// every step). Inputs are uploaded from the pointers given to input(); update the pointed-to data between runs.
struct Graph {
    ggml_context* c = nullptr;
    std::vector<std::pair<T*, const void*>> inputs;
    std::vector<T*> outputs;
    ggml_cgraph* g = nullptr;
    ggml_gallocr* alloc = nullptr;
    const Model* model = nullptr;
    const char* tag = "lato2";
    explicit Graph(const char* tag = "lato2");
    ~Graph();
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    T* input_f32(int64_t n0, int64_t n1, const float* data);       // n1 = 0: 1-D
    T* input_i32(int64_t n, const int32_t* data);
    // Allocates on the model's backend (first call), uploads every input, computes, and reads every output as floats.
    std::vector<std::vector<float>> run(const Model& m);
    double activations_gb() const;
};

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x);
T* ln(ggml_context* c, T* x, float eps);                                          // LayerNorm, no affine
T* ln_affine(ggml_context* c, const Model& m, const std::string& p, T* x, float eps);
// torch GroupNorm over [C, N] (statistics per group of C/G channels over all N points), then the affine p.weight/bias.
T* group_norm(ggml_context* c, const Model& m, const std::string& p, T* x, int groups, float eps);
T* modulate(ggml_context* c, T* x, T* shift, T* scale);                           // x * (1 + scale) + shift
// A [rows*k] vector's k-th chunk of `rows` (adaLN chunks), as [rows].
T* chunk(ggml_context* c, T* v, int64_t rows, int k);

// [C, N] -> q/k/v heads [hd, nh, N] from a fused projection with torch layout (N, parts, nh, hd).
T* split_heads(ggml_context* c, T* x, int hd, int nh, int part);
// Interleaved-pair 3D RoPE on [hd, nh, L]; cos/sin [half, L]. Output channels come out DE-INTERLEAVED
// (p * half + i for pair i, element p), the same for q and k, so q·k is unchanged (pixal3d.cpp's apply_rope).
T* rope(ggml_context* c, T* x, T* cos, T* sin);
// A per-head gamma [hd, nh] in rope()'s de-interleaved channel order (for RMS norms applied after the rotation).
T* deinterleave_gamma(ggml_context* c, T* gamma);
// Exact attention, chunked over queries. q [hd, nh, Lq], k/v [hd, nh, Lk] -> [hd*nh, Lq]. `group_q`/`group_k`
// ([Lq] / [Lk] f32, optional): a query only sees keys with the same group value (windowed attention).
T* attention(ggml_context* c, T* q, T* k, T* v, T* group_q = nullptr, T* group_k = nullptr);

// Host tables for the 3D RoPE of LATO.2 (TRELLIS RotaryPositionEmbedder / LATO.2 RotaryPositionPhasesEmbedder are the
// same formula): freq_dim = hd / 2 / 3, freqs 1 / 10000^(j / freq_dim), phases [x | y | z | identity pad] per token.
void rope_tables(const std::vector<Coord>& coords, int hd, std::vector<float>& cos, std::vector<float>& sin);
// TRELLIS AbsolutePositionEmbedder: per axis [sin(x·f) | cos(x·f)], freq_dim = C / 3 / 2, zero pad -> [C * N].
std::vector<float> abs_pos_embed(const std::vector<Coord>& coords, int C);
// TimestepEmbedder's frequency part: [cos(t·f) | sin(t·f)], 256 values, max period 10000.
std::vector<float> timestep_freq(float t);

// Convolution by gathering: out[:, o] = sum_t W_t · in[:, nbr[t * Nout + o]] (+ bias). `nbr` i32 [27 * Nout],
// tap-major, with Nin (= in->ne[1]) meaning "no neighbour" (a zero row). W ggml ne [Ci, 27, Co] (tap kd·9 + kh·3 + kw).
T* gconv(ggml_context* c, const Model& m, const std::string& p, T* in, T* nbr, int64_t Nout);
// 3x3x3 neighbour tables, sentinel = number of inputs. Submanifold (same coords in and out) and strided (stride 2,
// padding 1, dense grid of side `in_res`, outputs on the grid of side in_res / 2, both x-major).
std::vector<int32_t> nbr_submanifold(const std::vector<Coord>& coords);
std::vector<int32_t> nbr_dense(int res);
std::vector<int32_t> nbr_dense_stride2(int in_res);

} // namespace lato2

namespace lato2 {
// "name: n, mean, std, min, max" on stdout when LATO2_DEBUG is set.
void debug_stats(const char* name, const std::vector<float>& v);
}
