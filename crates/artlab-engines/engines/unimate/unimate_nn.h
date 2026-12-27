// unimate.cpp — UniMate (moves for any skeleton) for artlab, docs/rig-and-moves.md#any-shape. Apache-2.0; ports UniMate (MIT,
// github.com/Friedrich-M/UniMate at b78c780) and flan-t5's encoder (Apache-2.0, google/flan-t5-base).
//
// This header: loading a GGUF onto a ggml backend (Vulkan when there is one, else the CPU), a reusable graph runner,
// and the small layers both networks use. Tensors are feature-major like ggml: [C, N...].
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_gallocr;
struct ggml_backend;
struct ggml_backend_buffer;
struct gguf_context;

namespace unimate {
using T = ggml_tensor;

// The backend every model of a run shares.
struct Backend {
    ggml_backend* be = nullptr;
    bool gpu = false;
    explicit Backend(bool force_cpu);
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
};

// One GGUF's tensors in a backend buffer, by name, and its string metadata.
struct Model {
    const Backend& backend;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer* buf = nullptr;
    std::map<std::string, T*> tensors;
    std::map<std::string, std::string> meta;
    Model(const Backend& b, const std::string& path);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    T* get(const std::string& name) const;       // throws when missing
    T* try_get(const std::string& name) const;   // nullptr when missing
    size_t n_params() const;
};

// One graph, built once and run any number of times with new input data (the ODE solver runs the same graph at
// every step). Inputs are uploaded from the pointers given to input_*(); update the pointed-to data between runs.
struct Graph {
    ggml_context* c = nullptr;
    std::vector<std::pair<T*, const void*>> inputs;
    std::vector<T*> outputs;
    ggml_cgraph* g = nullptr;
    ggml_gallocr* alloc = nullptr;
    const Backend* backend = nullptr;
    Graph();
    ~Graph();
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    T* input_f32(std::vector<int64_t> ne, const float* data);
    T* input_i32(int64_t n, const int32_t* data);
    std::vector<std::vector<float>> run(const Backend& b);
};

// ggml_mul_mat with f32 accumulation (ggml-vulkan accumulates in f16 by default: 1e-3 errors, docs/rig-and-moves.md#any-shape).
T* mm(ggml_context* c, T* a, T* b);
// x @ W^T + b for torch Linear `p` (weight ggml ne [in, out]).
T* lin(ggml_context* c, const Model& m, const std::string& p, T* x);
// LlamaRMSNorm / T5LayerNorm over ne0: x / sqrt(mean(x^2) + eps) * p (a [ne0] weight).
T* rms(ggml_context* c, const Model& m, const std::string& p, T* x, float eps = 1e-6f);
// x * (1 + scale) + shift.
T* modulate(ggml_context* c, T* x, T* shift, T* scale);
// Rows [k*rows, (k+1)*rows) of a [rows*n, ...] tensor, contiguous.
T* rows(ggml_context* c, T* x, int64_t n_rows, int k);
// silu(x[:h]) * x[h:] over ne0 (SwiGLU's chunk), h = ne0 / 2.
T* swiglu(ggml_context* c, T* x);
// gelu with the tanh approximation, from exact ops (ggml's CPU gelu reads an f16 table).
T* gelu_tanh(ggml_context* c, T* x);
// Softmax attention per head. q [hd, nh, Lq, B], k/v [hd, nh, Lk, B]; bias (optional) [Lk, Lq, nh, 1|B] added to
// the scaled logits. Returns [hd*nh, Lq, B].
T* attention(ggml_context* c, T* q, T* k, T* v, float scale, T* bias = nullptr);
// torch.nn.MultiheadAttention `p` (in_proj_weight/bias, out_proj): q_in [C, Lq, B], k_in/v_in [C, Lk, B].
T* torch_mha(ggml_context* c, const Model& m, const std::string& p, T* q_in, T* k_in, T* v_in, int nh);

// "name: n mean std min max" on stderr when UNIMATE_DEBUG is set.
void debug_stats(const char* name, const std::vector<float>& v);
bool debug();

} // namespace unimate
