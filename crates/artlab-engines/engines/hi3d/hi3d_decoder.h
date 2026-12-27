// hi3d.cpp — Hi3D's sparse mesh decoder (SparconvVAE / PTv3MeshDecoder, docs/model-and-refine.md#hi3d): latent voxels -> per-corner
// SDF signs, distances and deformations on a grid 8x finer. Apache-2.0; ports Hi3D (Hi3D Open License 1.0) and its
// Pointcept / PTv3 parts (MIT).
//
// Host-orchestrated, one graph per grid level, because each 2x up stage keeps only the children its head predicts:
//   level 0: z_to_f -> mid (res, serialized attn "z", serialized attn "z-trans", res) -> dec3 (2 res) -> head
//   level 1..2: children = per-child slice of `proj` -> 2 res -> head
//   level 3: children -> 2 res -> conv_out (GroupNorm, SiLU, conv to 8 sign logits + 32 attributes)
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace trellis { struct Model; }

namespace hi3d {

struct Decoded {
    int resolution = 0;                         // latent grid x 8
    std::vector<std::array<int, 3>> coords;     // final voxels
    std::vector<float> sign_logits;             // [M * 8]   per-corner occupancy logits (corner order as FlexiCubes)
    std::vector<float> sdf;                     // [M * 8]   tanh
    std::vector<float> deform;                  // [M * 24]  tanh * 0.5, (corner, xyz)
};

// latents: [32 * N] channel-major, already de-normalised (sample * std + mean). on_level(level, points) per level.
Decoded decode(const trellis::Model& vae, const std::vector<std::array<int, 3>>& coords, const std::vector<float>& latents,
               int resolution, const std::function<void(int, int)>& on_level = {});

// Submanifold 3x3x3 neighbour table in sparse_submconv's layout (tap-major [27 * N], sentinel N).
// Tap kd*9 + kh*3 + kw at offset (kd-1, kh-1, kw-1) on (x, y, z), as pixal3d.cpp. Checked against spconv's weights on
// the first real mesh: the three other orders (axes reversed, offsets negated, both) give 5-12k fragments (docs/model-and-refine.md#hi3d).
std::vector<int32_t> neighbor_table(const std::vector<std::array<int, 3>>& coords);

// Morton code of PTv3's z-order (x bits at 3i+2, y at 3i+1, z at 3i).
uint64_t zorder(int x, int y, int z);

} // namespace hi3d
