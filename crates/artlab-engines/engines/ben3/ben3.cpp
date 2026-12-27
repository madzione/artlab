// BEN3 background removal in GGML (docs/images-for-3d.md#cut-out). Follows upstream's ben3.py (PramaLLC/BEN3 @ 7b3e49e):
//   ImageNet-normalized 1024² -> DINOv3 ViT-B/16 -> hidden states 2, 5, 8, 11 (outputs of blocks 2, 5, 8, 11; block 12
//   and the final norm are unused) -> DPT reassemble + RefineNet fusion -> score head (3 logits) and three mattes ->
//   sigmoid, keep the matte with the highest score.
// Every op is a stock ggml op that runs on Vulkan (direct conv, transposed conv, bilinear interpolate).
#include "ben3.h"
#include "dinov3.h"       // dinov3_rope_tables: the same 2-D RoPE (θ 100, head dim 64, 5 prefix tokens)
#include "npy.h"
#include "preprocess.h"
#include "trellis_model.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "stb_image.h"
#include "stb_image_resize.h"
#include "stb_image_write.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace trellis {
using T = ggml_tensor;

namespace {

constexpr int D = 768, NH = 12, HD = 64, NPREFIX = 5, PATCH = 16;
constexpr int FEATURE_BLOCKS[4] = {1, 4, 7, 10};   // zero-based: HF hidden_states[2, 5, 8, 11]
constexpr int LAST_BLOCK = 10;

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* layer_norm(ggml_context* c, const Model& m, const std::string& p, T* x) {
    x = ggml_norm(c, x, 1e-5f);
    return ggml_add(c, ggml_mul(c, x, m.get(p + ".weight")), m.get(p + ".bias"));
}

// half-split (NeoX) rope: x[HD,NH,N], cos/sin[HD,1,N]
T* rope_half(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t H = x->ne[1], N = x->ne[2];
    T* x1 = ggml_cont(c, ggml_view_3d(c, x, HD / 2, H, N, x->nb[1], x->nb[2], 0));
    T* x2 = ggml_cont(c, ggml_view_3d(c, x, HD / 2, H, N, x->nb[1], x->nb[2], (size_t)(HD / 2) * x->nb[0]));
    T* rh = ggml_concat(c, ggml_scale(c, x2, -1.0f), x1, 0);
    return ggml_add(c, ggml_mul(c, x, cos), ggml_mul(c, rh, sin));
}

T* attention(ggml_context* c, const Model& m, const std::string& p, T* x, T* cos, T* sin) {
    const int64_t N = x->ne[1];
    T* q = ggml_reshape_3d(c, lin(c, m, p + ".q_proj", x), HD, NH, N);
    T* k = ggml_reshape_3d(c, lin(c, m, p + ".k_proj", x), HD, NH, N);   // no bias
    T* v = ggml_reshape_3d(c, lin(c, m, p + ".v_proj", x), HD, NH, N);
    q = rope_half(c, q, cos, sin);
    k = rope_half(c, k, cos, sin);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [HD,N,NH]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
    T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, q2), nullptr, 1.0f / std::sqrt((float)HD), 0.0f);
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));   // [N,HD,NH]
    T* o = ggml_mul_mat(c, v2, kq);                         // [HD,N,NH]
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));       // [HD,NH,N]
    return lin(c, m, p + ".o_proj", ggml_reshape_2d(c, o, D, N));
}

T* bias4(ggml_context* c, T* x, T* b) { return ggml_add(c, x, ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1)); }

// Conv2d on [W,H,C,1] (kernel [KW,KH,Ci,Co]); bias when the GGUF has one.
T* conv(ggml_context* c, const Model& m, const std::string& p, T* x, int stride = 1, int pad = -1) {
    T* w = m.get(p + ".weight");
    if (pad < 0) pad = (int)w->ne[0] / 2;
    T* y = ggml_conv_2d_direct(c, w, x, stride, stride, pad, pad, 1, 1);
    if (T* b = m.try_get(p + ".bias")) y = bias4(c, y, b);
    return y;
}

// ConvTranspose2d, kernel [KW,KH,Co,Ci] (torch [Ci,Co,kH,kW]), padding p cropped from each side.
T* conv_t(ggml_context* c, const Model& m, const std::string& p, T* x, int stride, int crop = 0) {
    T* y = ggml_conv_transpose_2d_p0(c, m.get(p + ".weight"), x, stride);
    if (crop) {
        const int64_t W = y->ne[0] - 2 * crop, H = y->ne[1] - 2 * crop;
        y = ggml_cont(c, ggml_view_4d(c, y, W, H, y->ne[2], y->ne[3], y->nb[1], y->nb[2], y->nb[3],
                                      crop * y->nb[0] + crop * y->nb[1]));
    }
    return bias4(c, y, m.get(p + ".bias"));
}

T* resize(ggml_context* c, T* x, int64_t W, int64_t H) {
    if (x->ne[0] == W && x->ne[1] == H) return x;
    return ggml_interpolate(c, x, W, H, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR);   // align_corners=False
}

// ResidualConvUnit: relu -> conv1 (+BN, folded) -> relu -> conv2 (+BN, folded) -> + x.
T* rcu(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = conv(c, m, p + ".conv1", ggml_relu(c, x));
    y = conv(c, m, p + ".conv2", ggml_relu(c, y));
    return ggml_add(c, y, x);
}

// FeatureFusionBlock: (x0 + rcu1(x1)) -> rcu2 -> bilinear to W×H -> 1×1 out_conv.
T* fusion(ggml_context* c, const Model& m, const std::string& p, T* x0, T* x1, int64_t W, int64_t H) {
    T* out = x1 ? ggml_add(c, x0, rcu(c, m, p + ".resConfUnit1", x1)) : x0;
    out = rcu(c, m, p + ".resConfUnit2", out);
    return conv(c, m, p + ".out_conv", resize(c, out, W, H));
}

struct Graph {
    T* img = nullptr;
    T* cos = nullptr;
    T* sin = nullptr;
    T* scores = nullptr;   // [3]
    T* masks[3] = {};      // [S,S,1,1] logits
};

Graph build(ggml_context* c, const Model& m, int S) {
    const int Hp = S / PATCH, NP = Hp * Hp, Ntok = NP + NPREFIX;
    Graph g;
    g.img = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1);
    g.cos = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);
    g.sin = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);
    for (T* t : {g.img, g.cos, g.sin}) ggml_set_input(t);

    // Embeddings: [cls, 4 registers, patches (token = h*Wp + w)].
    T* pe = ggml_conv_2d(c, m.get("encoder.embeddings.patch_embeddings.weight"), g.img, PATCH, PATCH, 0, 0, 1, 1);
    pe = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3)), D, NP);
    pe = ggml_add(c, pe, m.get("encoder.embeddings.patch_embeddings.bias"));
    T* cls = ggml_reshape_2d(c, m.get("encoder.embeddings.cls_token"), D, 1);
    T* reg = ggml_reshape_2d(c, m.get("encoder.embeddings.register_tokens"), D, 4);
    T* x = ggml_concat(c, ggml_concat(c, cls, reg, 1), pe, 1);   // [D, Ntok]

    // Encoder blocks 0..10, keeping the patch tokens of blocks 1, 4, 7, 10 as [Wp,Hp,Co,1] after `projects.i`.
    T* feats[4] = {};
    int fi = 0;
    for (int i = 0; i <= LAST_BLOCK; ++i) {
        const std::string b = "encoder.layer." + std::to_string(i);
        T* y = attention(c, m, b + ".attention", layer_norm(c, m, b + ".norm1", x), g.cos, g.sin);
        x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale1.lambda1")));
        y = lin(c, m, b + ".mlp.up_proj", layer_norm(c, m, b + ".norm2", x));
        y = lin(c, m, b + ".mlp.down_proj", ggml_gelu_erf(c, y));
        x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale2.lambda1")));
        if (fi < 4 && i == FEATURE_BLOCKS[fi]) {
            T* tok = ggml_view_2d(c, x, D, NP, x->nb[1], (size_t)NPREFIX * x->nb[1]);
            T* pr = lin(c, m, "seg_head.projects." + std::to_string(fi), ggml_cont(c, tok));   // [Co, NP]
            const int64_t Co = pr->ne[0];
            feats[fi] = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, pr, Co, Hp, Hp), 2, 0, 1, 3));   // [Wp,Hp,Co]
            feats[fi] = ggml_reshape_4d(c, feats[fi], Hp, Hp, Co, 1);
            ++fi;
        }
    }

    // Reassemble: ×4, ×2, ×1, ×½, then 3×3 to 256 channels.
    const std::string h = "seg_head.";
    T* l1 = conv(c, m, h + "scratch.layer1_rn", conv_t(c, m, h + "resize_layers.0", feats[0], 4));
    T* l2 = conv(c, m, h + "scratch.layer2_rn", conv_t(c, m, h + "resize_layers.1", feats[1], 2));
    T* l3 = conv(c, m, h + "scratch.layer3_rn", feats[2]);
    T* l4 = conv(c, m, h + "scratch.layer4_rn", conv(c, m, h + "resize_layers.3", feats[3], 2, 1));

    T* p4 = fusion(c, m, h + "scratch.refinenet4", l4, nullptr, l3->ne[0], l3->ne[1]);
    T* p3 = fusion(c, m, h + "scratch.refinenet3", p4, l3, l2->ne[0], l2->ne[1]);
    T* p2 = fusion(c, m, h + "scratch.refinenet2", p3, l2, l1->ne[0], l1->ne[1]);
    T* p1 = fusion(c, m, h + "scratch.refinenet1", p2, l1, l1->ne[0] * 2, l1->ne[1] * 2);   // [S/2,S/2,256]

    // Score head: global average pool -> Linear 256→64 -> ReLU -> Linear 64→3.
    T* pooled = ggml_mean(c, ggml_reshape_2d(c, p1, p1->ne[0] * p1->ne[1], p1->ne[2]));   // [1, 256]
    pooled = ggml_reshape_2d(c, pooled, p1->ne[2], 1);
    T* s = ggml_relu(c, lin(c, m, h + "classifier_head.2", pooled));
    g.scores = lin(c, m, h + "classifier_head.4", s);

    // Mask head: 3×3 → ×2 (transposed conv k4 s2 p1) → ReLU → 3×3 → ReLU → to S² → three heads.
    T* f = conv(c, m, h + "mask_head.output_conv1", p1);
    f = ggml_relu(c, conv_t(c, m, h + "mask_head.upsample_2x.0", f, 2, 1));
    f = ggml_relu(c, conv(c, m, h + "mask_head.upsample_2x.2", f));
    f = resize(c, f, S, S);
    for (int k = 0; k < 3; ++k) {
        const std::string mh = h + "mask_head.mask_heads." + std::to_string(k);
        g.masks[k] = conv(c, m, mh + ".2", ggml_relu(c, conv(c, m, mh + ".0", f)));
    }
    return g;
}

}  // namespace

std::vector<float> ben3_matte(const Model& m, const std::vector<float>& chw, int S) {
    if (S % 32 != 0 || chw.size() != (size_t)3 * S * S) throw std::runtime_error("ben3: bad input size");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> rcos, rsin;
    dinov3_rope_tables(S, rcos, rsin);

    const size_t meta = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(16384, false) + (1 << 20);
    struct GgmlGuard {
        ggml_context* c = nullptr;
        ggml_gallocr_t alloc = nullptr;
        ~GgmlGuard() {
            if (alloc) ggml_gallocr_free(alloc);
            if (c) ggml_free(c);
        }
    } gg{ ggml_init({meta, nullptr, true}), nullptr };
    if (!gg.c) throw std::runtime_error("ben3: ggml_init failed");
    Graph g = build(gg.c, m, S);
    ggml_set_output(g.scores);
    ggml_cgraph* gr = ggml_new_graph_custom(gg.c, 16384, false);
    ggml_build_forward_expand(gr, g.scores);
    for (T* t : g.masks) {
        ggml_set_output(t);
        ggml_build_forward_expand(gr, t);
    }
    check_graph_supported(m.backend, gr, "ben3");
    gg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!gg.alloc || !ggml_gallocr_alloc_graph(gg.alloc, gr)) throw std::runtime_error("ben3: alloc failed");
    ggml_backend_tensor_set(g.img, chw.data(), 0, chw.size() * 4);
    ggml_backend_tensor_set(g.cos, rcos.data(), 0, rcos.size() * 4);
    ggml_backend_tensor_set(g.sin, rsin.data(), 0, rsin.size() * 4);
    if (ggml_backend_graph_compute(m.backend, gr) != GGML_STATUS_SUCCESS) throw std::runtime_error("ben3: compute failed");
    ggml_backend_synchronize(m.backend);

    const std::vector<float> scores = tensor_to_f32(g.scores);
    int best = 0;
    for (int k = 1; k < 3; ++k)
        if (scores[k] > scores[best]) best = k;
    std::vector<float> out = tensor_to_f32(g.masks[best]);   // [S,S] row-major
    for (float& v : out) v = 1.0f / (1.0f + std::exp(-v));

    if (const char* dir = std::getenv("BEN3_DUMP"); dir && *dir) {
        npy::save(std::string(dir) + "/scores.npy", scores.data(), {3});
        for (int k = 0; k < 3; ++k) {
            std::vector<float> mk = tensor_to_f32(g.masks[k]);
            npy::save(std::string(dir) + "/mask" + std::to_string(k) + ".npy", mk.data(), {S, S});
        }
    }
    const size_t act = ggml_gallocr_get_buffer_size(gg.alloc, 0);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("      [ben3] S=%d scores %.3f %.3f %.3f -> matte %d, %.2fs, activations %.0f MB\n", S, scores[0], scores[1],
           scores[2], best, dt, act / 1048576.0);
    return out;
}

std::vector<unsigned char> ben3_cutout(const std::string& path, const Model& m, int& sz) {
    int W, H, ch;
    struct StbiGuard {
        unsigned char* p = nullptr;
        ~StbiGuard() { if (p) stbi_image_free(p); }
    } img_guard{ stbi_load(path.c_str(), &W, &H, &ch, 4) };
    unsigned char* img = img_guard.p;
    if (!img) { fprintf(stderr, "ben3_cutout: cannot load %s\n", path.c_str()); sz = 0; return {}; }
    // Upstream squashes the picture to 1024² (Lanczos), and resizes the matte back to the picture's size (bilinear).
    const int R = 1024;
    std::vector<unsigned char> rs((size_t)R * R * 4);
    stbir_resize_uint8_generic(img, W, H, 0, rs.data(), R, R, 0, 4, STBIR_ALPHA_CHANNEL_NONE, 0, STBIR_EDGE_CLAMP,
                               STBIR_FILTER_CATMULLROM, STBIR_COLORSPACE_LINEAR, nullptr);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> chw((size_t)3 * R * R);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < R * R; ++i) chw[(size_t)c * R * R + i] = (rs[(size_t)i * 4 + c] / 255.0f - mean[c]) / stdv[c];
    std::vector<float> a1024 = ben3_matte(m, chw, R);
    std::vector<float> alpha((size_t)W * H);
    if (!stbir_resize_float_generic(a1024.data(), R, R, 0, alpha.data(), W, H, 0, 1, STBIR_ALPHA_CHANNEL_NONE, 0,
                                    STBIR_EDGE_CLAMP, STBIR_FILTER_TRIANGLE, STBIR_COLORSPACE_LINEAR, nullptr)) {
        sz = 0;
        return {};
    }
    for (float& v : alpha) v = std::min(1.0f, std::max(0.0f, v));
    if (const char* dir = std::getenv("BEN3_DUMP"); dir && *dir) {   // the matte at the picture's size, 8-bit
        std::vector<unsigned char> a8(alpha.size());
        for (size_t i = 0; i < alpha.size(); ++i) a8[i] = (unsigned char)std::lround(alpha[i] * 255.0f);
        stbi_write_png((std::string(dir) + "/alpha.png").c_str(), W, H, 1, a8.data(), W);
    }
    std::vector<unsigned char> crop = alpha_to_cutout(img, W, H, alpha, sz);
    return crop;
}

}  // namespace trellis
