// lato2.cpp — LATO.2's networks (docs/game-ready.md#triangles-with-lato2): DINOv2-L/14 with registers, V-Flow, V-VAE decoder + offset head,
// voxel encoder, T-Flow, T-VAE decoder + pair classifier. Weights from lato2.gguf (prefixes vf. vv. oh. ve. tf. tv.,
// made by artlab's converter) and dinov2-reg-large.gguf. Host feature arrays are token-major [N][C] (= ggml [C, N]).
// Apache-2.0; ports LATO.2 (MIT) at 650b48f and transformers' Dinov2WithRegistersModel (Apache-2.0).
#pragma once
#include "lato2_nn.h"

#include <functional>
#include <memory>

namespace lato2 {

constexpr int kDinoSize = 518;        // V-Flow's image_resolution
constexpr int kDinoTokens = 1374;     // 1 + 4 registers + 37²
constexpr int kLatent = 32;           // V-Flow / V-VAE latent channels
constexpr int kZ = 16;                // T-Flow / T-VAE latent channels
constexpr int kMaxVertices = 10000;   // T-Flow's max_vertices (and its 1D position table)

// DINOv2-L/14 with registers on a 518² RGB picture: the pre-norm tokens, then LayerNorm without affine
// (LATO.2's DinoV2Encoder). Returns [1374 * 1024].
std::vector<float> dino_encode(const Model& dino, const uint8_t* rgb);

// V-Flow on the active 64³ voxels: one graph, run twice per step (with and without the image).
class VFlow {
public:
    VFlow(const Model& m, const std::vector<Coord>& coords);
    ~VFlow();
    // velocity [N * 32] at flow time t (0..1; the model sees t·1000) for a target vertex count.
    std::vector<float> forward(const std::vector<float>& x, float t, float vertices, const std::vector<float>& cond);
private:
    const Model& m_;
    std::unique_ptr<Graph> g_;
    std::vector<float> x_, tf_, df_, cond_, cos_, sin_;
};

struct Vertices {
    std::vector<Coord> cells;                     // on the 1024³ grid
    std::vector<std::array<float, 3>> offsets;    // offset head, (-1, 1) half-cells
};
using Log = std::function<void(const std::string&)>;

// V-VAE decoder from V-Flow's latent [N * 32] on `coords` (64³) to vertex cells, then the offset head.
Vertices vvae_decode(const Model& m, const std::vector<Coord>& coords, const std::vector<float>& latent, float threshold, const Log& log);

// Voxel encoder: the 64³ occupancy of `active` -> 8³ = 512 tokens [512 * 256] (3D sin/cos added).
std::vector<float> voxel_encode(const Model& m, const std::vector<Coord>& active);

// T-Flow over the vertices (cells on 1024³), conditioned on the voxel tokens: one graph, run once per step.
class TFlow {
public:
    TFlow(const Model& m, const std::vector<Coord>& cells, const std::vector<float>& voxel_tokens);
    ~TFlow();
    std::vector<float> forward(const std::vector<float>& z, float t);   // [N * 16]
private:
    const Model& m_;
    std::unique_ptr<Graph> g_;
    std::vector<float> z_, tf_, coords_, pos_, cond_, cos_, sin_;
};

// T-VAE decoder + connection blocks + pair classifier: every pair (u < v) whose logit is above `threshold`.
std::vector<std::array<uint32_t, 2>> tvae_edges(const Model& m, const std::vector<Coord>& cells, const std::vector<float>& z, float threshold);

} // namespace lato2
