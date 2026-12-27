// BEN3 background removal (PramaLLC, open hypothesis generator; docs/images-for-3d.md#cut-out) in GGML:
// DINOv3 ViT-B/16 (blocks 1–11) + a DPT head with three candidate mattes and a score head that picks one.
// Weights: ben3.gguf, converted by artlab from ben3.pth (BatchNorms folded; crates/artlab-engines/src/ben3.rs).
#pragma once
#include <string>
#include <vector>

namespace trellis {
struct Model;

// Matte for an ImageNet-normalized S×S picture `chw` (torch [3,S,S] == ggml [S,S,3,1]; S a multiple of 32,
// BEN3 runs at 1024). Returns the picked matte after the sigmoid, [S*S] row-major, in 0..1.
// BEN3_DUMP=<dir> also writes the three scores and the three mattes there (.npy) for checks.
std::vector<float> ben3_matte(const Model& m, const std::vector<float>& chw, int S);

// BEN3 background removal of the picture at `path`, like birefnet_cutout: the matte at 1024², restored to the
// picture's own size, then bbox-crop and premultiply -> square RGBA uint8 cutout (size in `sz`).
std::vector<unsigned char> ben3_cutout(const std::string& path, const Model& m, int& sz);

} // namespace trellis
