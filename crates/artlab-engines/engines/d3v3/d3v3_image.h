// d3v3 engine (docs/model-and-refine.md#vecshape--direct3d-v3): picture preparation shared by VecShape and Direct3D-V3, matching PIL's and
// torch's antialiased resampling. Copyright 2026 the artlab authors, Apache-2.0.
#pragma once
#include <cstdint>
#include <vector>

namespace d3v3 {

// Triangle = PIL BILINEAR / torch bilinear with antialias; cubic = PIL BICUBIC / torch bicubic with antialias (a = −0.5).
enum class Filter { triangle, cubic };

// Separable resample of a channel-last image (C channels), horizontal pass first (PIL's order). `round8` rounds and
// clamps to 8 bits after each pass (PIL on an 8-bit image).
std::vector<double> resample(const std::vector<double>& src, int w, int h, int C, int ow, int oh, Filter f, bool round8);

// Direct3D-V3's prepare_image + DINOv3FeatureExtractor input: crop to the alpha box (when the cut-out covers ≥ 0.1 %),
// composite over grey 127 (uint8, truncated), channels flipped to BGR, centred on a white square, PIL bilinear to
// 1536, then torch bicubic (antialiased) to S unless S is 1536, ImageNet-normalised. Returns [3, S, S].
std::vector<float> d3v3_pixels(const uint8_t* rgba, int w, int h, int S);

} // namespace d3v3
