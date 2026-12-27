// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): Direct3D-V3's SparseDiT and PixelAttentionDecoder over 8³ SDF patches.
// Ports DreamTechAI/Direct3D-V3 @ 9429fd8 (MIT): `sparse_dit.py`, `sparse_atten.py`, `decoder.py`.
// Copyright 2026 the artlab authors, Apache-2.0.
//
// Memory: at 150–180k tokens one f32 activation is ~1 GB, so the residual stream lives in a persistent f32 buffer,
// q/k/v, the attention output and the U-Net skips in f16 buffers, and every block runs as three graphs:
//   A  token chunks: (skip merge) -> norm1 + modulation -> q/k/v -> RoPE -> q/k RMSNorm -> QKV (f16)
//   B  windowed self-attention, half the heads in the regular windows, half in the shifted ones -> O (f16)
//   C  token chunks: out_proj + gate -> cross-attention to the picture -> norm3 + modulation -> MLP + gate
// The decoder's two blocks run the same way on the patches' compact tokens.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "d3v3_nn.h"

namespace d3v3 {

struct DitConfig {
    int hidden = 1536, heads = 16, head_dim = 96, ctx_dim = 5120, depth = 22, patch = 8, dec_ch = 4, dec_blocks = 2;
    int window = 64, shift = 32;
    float time_factor = 1000.0f;
    static DitConfig from(const Model& m);   // depth, decoder width from the weights; window/shift from the config
};

class Denoiser {
public:
    // coords: the occupied patches (x, y, z on the res/8 grid).
    Denoiser(const Model& m, const std::vector<std::array<int, 3>>& coords, int chunk = 16384, int host_skips_from = 60000);
    ~Denoiser();
    int N() const { return N_; }
    // The picture features [5120 · M] token-major, uploaded once (a persistent f32 tensor).
    void set_context(const std::vector<float>& ctx, int M);
    // x0 prediction for noisy SDF patches x [512 · N] (patch-major, voxel (dx·8 + dy)·8 + dz) at t in [0, 1),
    // with the picture (`cond`, after set_context) or without it (all-zero features, upstream's unconditional pass).
    std::vector<float> forward(const std::vector<float>& x, float t, bool cond);
    size_t persistent_bytes() const;
    size_t graph_peak() const;

private:
    // Graph B: windowed self-attention of the q/k/v in QKV_ (heads [0, H/2) regular windows, the rest shifted) -> O_.
    void window_attention(const char* tag);
    // Graph A's tail for a chunk: q/k/v [3·hidden, n] -> RoPE + RMSNorm on q/k -> QKV_ columns [n0, n0 + n).
    void store_qkv(ggml_context* c, Io& io, T* qkv, const std::string& attn, int64_t n0, int64_t n);
    int skip_slot(int layer) const;   // persistent slot of a layer's output popped later, or -1
    const Model& m_;
    DitConfig cfg_;
    int N_ = 0, chunk_ = 0;
    std::vector<int32_t> fwd_[2];   // token indices sorted by window, per partition
    bool host_skips_ = false;
    std::vector<std::vector<uint16_t>> host_;   // the skips in RAM (f16), when host_skips_
    std::vector<std::vector<int>> ranges_[2];   // [start, end) per window in sorted order
    std::vector<float> rcos_, rsin_;            // [48 · N]
    Persist p_;
    std::unique_ptr<Persist> ctxp_;
    T* ctx_ = nullptr;
    int M_ = 0;
    T *X_ = nullptr, *XN_ = nullptr, *QKV_ = nullptr, *O_ = nullptr, *D_ = nullptr, *cos_ = nullptr, *sin_ = nullptr;
    T* fwdT_[2] = {};
    std::vector<T*> skips_;
    std::unique_ptr<Exec> exec_;
};

} // namespace d3v3
