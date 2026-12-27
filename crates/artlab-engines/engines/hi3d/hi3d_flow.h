// hi3d.cpp — Hi3D v1.0's sparse flow transformer (Sparc3DTransformer, docs/model-and-refine.md#hi3d) on top of pixal3d.cpp's ops.
// Copyright 2026 the artlab authors, Apache-2.0. Ports Hi3D v1.0 code (Hi3D Open License Agreement 1.0,
// OCEANO HK HOLDING LIMITED) and TRELLIS parts (MIT); see NOTICE.
//
// One graph per voxel set (the coords stay fixed for a whole pass), re-run for every sampler evaluation:
//   input_layer (32 -> 256) -> res block (256) -> res block with 2x downsample (256 -> 2112)
//   -> 24 transformer blocks (pixal3d.cpp's TRELLIS.2 block, RoPE before the QK norm, no cross QK norm)
//   -> res block with 2x upsample on [h, skip] (4224 -> 256) -> res block on [h, skip] (512 -> 256)
//   -> LayerNorm (no affine) -> out_layer (256 -> 32).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dit.h"

struct ggml_context;
struct ggml_cgraph;
struct ggml_tensor;
typedef struct ggml_gallocr* ggml_gallocr_t;

namespace trellis { struct Model; }

namespace hi3d {

// Hi3D's RoPE phases for the transformer's (downsampled) coords: TRELLIS 3-axis frequencies, rescaled once a
// coordinate reaches 64 (`RotaryPositionEmbedder._update_freqs`, train length 64). data[token * half + pair].
void rope_tables(const std::vector<std::array<int, 3>>& coords, int head_dim, std::vector<float>& cos,
                 std::vector<float>& sin);

class Flow {
public:
    // coords: the pass's voxels on its structure grid (64 / 128 / 192). n_cond: image tokens (2917).
    Flow(const trellis::Model& m, const std::vector<std::array<int, 3>>& coords, int n_cond);
    ~Flow();
    // x: [32 * N] channel-major latent; t_scaled = 1000 * t; cond: [2048 * n_cond]. Returns the velocity [32 * N].
    std::vector<float> forward(const std::vector<float>& x, float t_scaled, const float* cond);
    int N() const { return N_; }
    int Nc() const { return Nc_; }              // transformer tokens after the 2x downsample
    size_t alloc_bytes() const { return alloc_bytes_; }

private:
    const trellis::Model& m_;
    trellis::DiTParams p_;
    int N_ = 0, Nc_ = 0, Lc_ = 0;
    ggml_context* ctx_ = nullptr;
    ggml_cgraph* g_ = nullptr;
    ggml_gallocr_t alloc_ = nullptr;
    ggml_tensor *x_ = nullptr, *tf_ = nullptr, *cond_ = nullptr, *cos_ = nullptr, *sin_ = nullptr, *out_ = nullptr;
    ggml_tensor *nbr_f_ = nullptr, *nbr_c_ = nullptr, *child_ = nullptr, *inv_cnt_ = nullptr, *parent_ = nullptr;
    // host copies, re-uploaded every forward (gallocr may reuse input buffers)
    std::vector<int32_t> nbr_f_h_, nbr_c_h_, child_h_, parent_h_;
    std::vector<float> inv_cnt_h_, cos_h_, sin_h_;
    size_t alloc_bytes_ = 0;
};

} // namespace hi3d
