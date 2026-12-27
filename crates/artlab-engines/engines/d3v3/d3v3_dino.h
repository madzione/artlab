// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): DINOv3 ViT-H+/16 picture features for Direct3D-V3 — the outputs of
// blocks 4, 8, 16 and 32, each through the final (affine) LayerNorm, concatenated: [5120, Ntok] with all tokens
// (cls, 4 registers, (S/16)² patches). Ports transformers' DINOv3ViTModel as upstream's DINOv3FeatureExtractor uses
// it. Copyright 2026 the artlab authors, Apache-2.0.
#pragma once
#include <vector>

namespace trellis { struct Model; }

namespace d3v3 {

// chw: [3, S, S] from d3v3_pixels. Returns token-major features [Ntok · 4·width]; *ntok receives Ntok.
std::vector<float> dinov3_features(const trellis::Model& m, const std::vector<float>& chw, int S, int* ntok);

} // namespace d3v3
