// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): VecShape, picture -> coarse mesh. Ports DreamTechAI/VecShape @ d92b1cb
// (MIT): `VecSetDiT`, `ShapeVAEDecoder`, `sample_velocity`, `prepare_image`. The grid evaluation and the decoder's
// attention are our own (exact attention over all keys, our narrow-band refinement); FlashVDM's region attention and
// nested lattice are not ported (docs/model-and-refine.md#vecshape--direct3d-v3). Copyright 2026 the artlab authors, Apache-2.0.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "d3v3_mesh.h"

namespace trellis { struct Model; }

namespace vecshape {

// prepare_image for an RGBA cut-out: crop to the alpha's bounding box (when it covers at least 0.1 % of the picture),
// composite over white (truncated to 8 bits), pad to a white square, PIL bilinear to 1024 (8-bit), then torchvision's
// antialiased bilinear to `S` and ImageNet normalisation -> CHW floats. `bgr` swaps red and blue (upstream's
// RGB-input path; docs/model-and-refine.md#vecshape--direct3d-v3 spike F).
std::vector<float> prepare_pixels(const uint8_t* rgba, int w, int h, int S = 518, bool bgr = false);

// DINOv2-large last_hidden_state at S (a multiple of 14; 518 = native, no position resize): [ntok · 1024].
std::vector<float> dinov2_encode(const trellis::Model& m, const std::vector<float>& chw, int S = 518);

struct Options {
    int steps = 50;
    float cfg = 5.0f;
    int latents = 4096;
    uint64_t seed = 2026;
    int resolution = 512;        // nominal grid (the final lattice has 2^k·63 + 1 = 505 points per axis)
    float bounds = 1.01f;
    float band = 0.95f;          // |tanh(field)| below this, or a sign change, is refined
    int query_batch = 16384;     // field points per graph
};

// Euler sampling of the DiT (cond and uncond as a batch of two, the uncond with all-zero picture tokens): latents
// [latents · 64] token-major.
std::vector<float> sample(const trellis::Model& dit, const std::vector<float>& cond, int ncond, const Options& o);

// The decoder's 20 blocks once: latents / 0.76 -> shape features [4096 · 1536].
std::vector<float> decode_features(const trellis::Model& dec, const std::vector<float>& latents, int n);

// tanh(field) at points xyz [3 · P] (xyz per point).
std::vector<float> field(const trellis::Model& dec, const std::vector<float>& features, int n,
                         const std::vector<float>& xyz, int batch);

// The field on the nominal grid, coarse to fine: a full 64³ lattice, then three 2× refinements that evaluate only
// around the surface and copy the nearest coarser value elsewhere. Returns the final lattice (side³) and its side.
std::vector<float> sample_grid(const trellis::Model& dec, const std::vector<float>& features, int n, const Options& o,
                               int& side);

// Marching cubes on the lattice, vertices mapped like upstream (index / (resolution + 1) · 2·bounds − bounds).
d3v3::Mesh extract(const std::vector<float>& grid, int side, const Options& o);

} // namespace vecshape
