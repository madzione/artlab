// unimate.cpp — the two networks: flan-t5's encoder (text → one pooled 768-vector) and UniMate's denoiser (graph
// attention + adaLN, `unimate_uniml3d_f60_v3`), docs/rig-and-moves.md#the-engine.
#pragma once
#include "unimate_nn.h"

#include <memory>

namespace unimate {

// T5 v1.1 encoder `t5` (artlab's names, see crates/artlab-engines/src/unimate.rs::t5_name): token ids (with the
// final </s>) → the last hidden state mean-pooled over every token, as upstream's T5Conditioner (pool=True).
std::vector<float> t5_encode(const Model& t5, const std::vector<int32_t>& ids);

// T5's bidirectional relative-position bucket (32 buckets, max distance 128), for key − query offset `rel`.
int t5_bucket(int rel, int num_buckets = 32, int max_distance = 128);

// TimestepEmbedder's frequency part: [cos(t·f) | sin(t·f)], 256 values, max period 10000.
std::vector<float> timestep_freq(float t);

// One skeleton's condition, joints in UniMate's order (artlab's condition builder, docs/rig-and-moves.md#any-shape).
struct Skeleton {
    int J = 0;
    std::vector<int32_t> parents;   // [J], -1 for the root
    std::vector<float> tpos;        // [J][12] normalised rest rows (position, identity 6D, zero velocity)
    std::vector<int32_t> depth;     // [J]
    std::vector<int32_t> relation;  // [J*J], row = query joint
    std::vector<int32_t> distance;  // [J*J], clamped at 5
    std::vector<float> spectral;    // [J][8]
    std::vector<float> names;       // [J][768] pooled T5 embeddings of the joint labels
};

// The denoiser for one skeleton and F frames, with classifier-free guidance batched in one graph (cond, uncond).
// velocity(x, t) = uncond + cfg · (cond − uncond); cfg ≤ 1 runs the conditional branch alone.
struct Denoiser {
    const Model& m;
    const Backend& be;
    Skeleton sk;
    int F;
    float cfg;
    std::vector<float> caption;   // [768] pooled caption embedding (zeros = unconditional)

    Denoiser(const Model& m, const Backend& be, Skeleton sk, int frames, float cfg, std::vector<float> caption);
    ~Denoiser();
    // x: [F][J][12] normalised features at time t ∈ [0, 1] → the velocity, same layout.
    std::vector<float> velocity(const std::vector<float>& x, float t);
    int evaluations = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace unimate
