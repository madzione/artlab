// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): VecShape and Direct3D-V3 (DreamTechAI, MIT) in GGML. Shared graph helpers.
// Copyright 2026 the artlab authors, Apache-2.0.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"

namespace trellis { struct Model; }
struct ggml_cgraph;
struct ggml_gallocr;
struct ggml_backend_buffer;

namespace d3v3 {
using T = ggml_tensor;
using trellis::Model;

// y = W x (+ b when the GGUF has one).
T* lin(ggml_context* c, const Model& m, const std::string& p, T* x);
// LayerNorm over ne[0]; affine when w/b are given.
T* layernorm(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr);
// [D·H, N] -> per-head norm over the head's D channels (LayerNorm with weight+bias, or RMSNorm with weight only),
// returned as [D, H, N]. `b` null means RMSNorm.
T* head_norm(ggml_context* c, T* x, int D, int H, float eps, T* w, T* b);

// Exact softmax attention, queries chunked so no score matrix passes `max_scores` elements.
// q [D, H, Nq], k/v [D, H, Nk] (any strides) -> [D·H, Nq]. scale = 1/sqrt(D) when 0.
T* attention(ggml_context* c, T* q, T* k, T* v, float scale = 0.0f, int64_t max_scores = 256ll << 20);

// GELU as torch.nn.GELU() (erf).
inline T* gelu(ggml_context* c, T* x) { return ggml_gelu_erf(c, x); }

// One graph run: `build` makes the graph from inputs it registers (tensor, host data), the outputs are read back.
struct Inputs {
    std::vector<std::pair<T*, const void*>> list;
    T* f32(ggml_context* c, const float* data, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1);
    T* i32(ggml_context* c, const int32_t* data, int64_t n0);
};
// A graph built and allocated once and run many times; `run` uploads new data for the inputs (in the order `build`
// registered them; a null pointer re-sends the build-time data) and reads the outputs back.
class Graph {
public:
    Graph(const Model& m, const char* tag, const std::function<std::vector<T*>(ggml_context*, Inputs&)>& build);
    ~Graph();
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    std::vector<std::vector<float>> run(const std::vector<const void*>& data = {});
    size_t activations() const { return act_; }

private:
    const Model& m_;
    std::string tag_;
    ggml_context* ctx_ = nullptr;
    ggml_cgraph* g_ = nullptr;
    ggml_gallocr* alloc_ = nullptr;
    Inputs in_;
    std::vector<T*> outs_;
    size_t act_ = 0;
};

// Graphs built on the fly and run on one shared allocator (its buffer is reused and grows as needed). `build` fills
// `io`: the inputs to upload, the nodes to compute (e.g. ggml_cpy into persistent tensors) and the tensors to read.
struct Io : Inputs {
    std::vector<T*> nodes, read;
};
class Exec {
public:
    explicit Exec(const Model& m);
    ~Exec();
    Exec(const Exec&) = delete;
    Exec& operator=(const Exec&) = delete;
    std::vector<std::vector<float>> run(const char* tag, const std::function<void(ggml_context*, Io&)>& build);
    size_t peak() const { return peak_; }

private:
    const Model& m_;
    ggml_gallocr* alloc_ = nullptr;
    size_t peak_ = 0;
};

// Device tensors that outlive graphs (activations kept between blocks), in their own backend buffer.
class Persist {
public:
    Persist() = default;
    ~Persist();
    Persist(const Persist&) = delete;
    Persist& operator=(const Persist&) = delete;
    // Declare with `make` before `alloc`.
    T* make(ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1);
    void alloc(const Model& m);
    size_t bytes() const;

private:
    ggml_context* ctx_ = nullptr;
    ggml_backend_buffer* buf_ = nullptr;
};

std::vector<std::vector<float>> run_graph(const Model& m, const char* tag,
                                          const std::function<std::vector<T*>(ggml_context*, Inputs&)>& build,
                                          size_t* activations = nullptr);

// The timestep embedding of diffusers' `Timesteps` (flip_sin_to_cos=False, shift 0): [sin | cos], max period 10000.
std::vector<float> timestep_embedding(float t, int dim);

// Seeded standard normal noise (not torch's stream: seeds never match upstream across implementations anyway).
std::vector<float> randn(size_t n, uint64_t seed);

// Progress line for artlab: "[d3v3] <stage> <done>/<total>".
void progress(const char* stage, int done, int total);

} // namespace d3v3
