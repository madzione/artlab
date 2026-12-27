// hi3d.cpp — Hi3D's image conditioning (sparc3d/models/conditioners/image.py + utils/image.py, docs/model-and-refine.md#hi3d):
// frame the cut-out like `prepare_image`, encode it with DINOv2-large at 756² (2,917 tokens) and CLIP ViT-L/14 at
// 224² (pooled), L2-normalise both and concatenate to [2917, 2048]. Apache-2.0; ports Hi3D (Hi3D Open License 1.0)
// and follows transformers 4.46.3's Dinov2Model / CLIPVisionModel (Apache-2.0).
#pragma once
#include <cstdint>
#include <vector>

namespace trellis { struct Model; }

namespace hi3d {

struct Rgb {
    int w = 0, h = 0;
    std::vector<uint8_t> px;   // RGB, row-major
};

// prepare_image: crop to the smallest square around the opaque pixels (alpha > 0), composite over white, pad to a
// square 1.2× larger, subject centred. `rgba` row-major RGBA. Fully opaque images keep their whole extent.
Rgb prepare_image(const uint8_t* rgba, int w, int h);

// torch F.interpolate(bilinear, align_corners=False, no antialias) to S×S, /255, normalised -> CHW floats.
std::vector<float> dino_pixels(const Rgb& img, int S = 756);
// PIL resize(LANCZOS) to S×S (8-bit result, as PIL gives), /255, CLIP-normalised -> CHW floats.
std::vector<float> clip_pixels(const Rgb& img, int S = 224);

// DINOv2-large last_hidden_state (final LayerNorm included), [ntok * 1024] token-major. S must be a multiple of 14.
std::vector<float> dinov2_encode(const trellis::Model& m, const std::vector<float>& chw, int S = 756);
// CLIP ViT-L/14 pooler_output (post_layernorm of the CLS token), [1024].
std::vector<float> clip_encode(const trellis::Model& m, const std::vector<float>& chw);

// The whole conditioner: [2917 * 2048] token-major (DINO tokens ++ the CLIP vector, each L2-normalised).
std::vector<float> condition(const trellis::Model& dino, const trellis::Model& clip, const Rgb& prepared);

} // namespace hi3d
