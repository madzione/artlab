// d3v3 engine: DINOv3 ViT-H+/16 features (see d3v3_dino.h). Apache-2.0.
//
// Weights by transformers' names (the converter keeps them): embeddings.{cls_token, register_tokens,
// patch_embeddings.weight/bias}; layer.N.{norm1, attention.{q,k,v,o}_proj, layer_scale1.lambda1, norm2,
// mlp.{gate,up,down}_proj, layer_scale2.lambda1}; norm. Gated MLP: down(silu(gate(x)) · up(x)). RoPE on the patch
// tokens only, θ 100, half-split, as pixal3d.cpp's ViT-L (dinov3_rope_tables, the same for every 64-wide head).
#include "d3v3_dino.h"

#include "d3v3_nn.h"
#include "dinov3.h"
#include "trellis_model.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace d3v3 {

namespace {

const int kLayers[4] = { 4, 8, 16, 32 };

double json_num(const std::string& j, const std::string& key, double fallback) {
    const size_t p = j.find("\"" + key + "\"");
    if (p == std::string::npos) return fallback;
    return std::atof(j.c_str() + j.find(':', p) + 1);
}

// Half-split rope on x [HD, NH, N] with tables [HD, 1, N].
T* rope_half(ggml_context* c, T* x, T* cs, T* sn) {
    const int64_t HD = x->ne[0], H = x->ne[1], N = x->ne[2];
    T* x1 = ggml_cont(c, ggml_view_3d(c, x, HD / 2, H, N, x->nb[1], x->nb[2], 0));
    T* x2 = ggml_cont(c, ggml_view_3d(c, x, HD / 2, H, N, x->nb[1], x->nb[2], (size_t)(HD / 2) * x->nb[0]));
    T* rh = ggml_concat(c, ggml_scale(c, x2, -1.0f), x1, 0);
    return ggml_add(c, ggml_mul(c, x, cs), ggml_mul(c, rh, sn));
}

} // namespace

std::vector<float> dinov3_features(const Model& m, const std::vector<float>& chw, int S, int* ntok) {
    if (S % 16) throw std::invalid_argument("dinov3: size must be a multiple of 16");
    const int Hp = S / 16, NP = Hp * Hp;
    const int nreg = (int)m.get("embeddings.register_tokens")->ne[1];
    const int N = NP + 1 + nreg;
    const int W = (int)m.get("embeddings.patch_embeddings.bias")->ne[0];
    const int heads = (int)json_num(m.config_json, "num_attention_heads", 20), HD = W / heads;
    const float eps = (float)json_num(m.config_json, "layer_norm_eps", 1e-5);
    int depth = 0;
    while (m.has("layer." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth < 32 || HD != 64 || nreg != 4) throw std::runtime_error("dinov3: expected ViT-H+/16 (32 blocks, 64-wide heads, 4 registers)");
    std::vector<float> rcos, rsin;
    trellis::dinov3_rope_tables(S, rcos, rsin);   // [N · 64], prefix = 1 + 4 tokens
    auto out = run_graph(m, "d3v3-dinov3", [&](ggml_context* c, Inputs& in) -> std::vector<T*> {
        T* img = in.f32(c, chw.data(), S, S, 3, 1);
        T* cs = in.f32(c, rcos.data(), HD, 1, N);
        T* sn = in.f32(c, rsin.data(), HD, 1, N);
        T* pe = ggml_conv_2d(c, m.get("embeddings.patch_embeddings.weight"), img, 16, 16, 0, 0, 1, 1);   // [Wp, Hp, W, 1]
        pe = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3)), W, NP);   // token = h·Hp + w
        pe = ggml_add(c, pe, m.get("embeddings.patch_embeddings.bias"));
        auto f32 = [&](T* t, int n) { return ggml_cast(c, ggml_reshape_2d(c, t, W, n), GGML_TYPE_F32); };
        T* x = ggml_concat(c, ggml_concat(c, f32(m.get("embeddings.cls_token"), 1), f32(m.get("embeddings.register_tokens"), nreg), 1), pe, 1);
        std::vector<T*> feats;
        for (int i = 0; i < depth; ++i) {
            const std::string b = "layer." + std::to_string(i);
            T* h = layernorm(c, x, eps, m.get(b + ".norm1.weight"), m.get(b + ".norm1.bias"));
            auto heads3 = [&](T* t) { return ggml_reshape_3d(c, t, HD, heads, N); };
            T* q = rope_half(c, heads3(lin(c, m, b + ".attention.q_proj", h)), cs, sn);
            T* k = rope_half(c, heads3(lin(c, m, b + ".attention.k_proj", h)), cs, sn);
            T* v = heads3(lin(c, m, b + ".attention.v_proj", h));
            h = lin(c, m, b + ".attention.o_proj", attention(c, q, k, v));
            x = ggml_add(c, x, ggml_mul(c, h, m.get(b + ".layer_scale1.lambda1")));
            h = layernorm(c, x, eps, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
            h = ggml_mul(c, ggml_silu(c, lin(c, m, b + ".mlp.gate_proj", h)), lin(c, m, b + ".mlp.up_proj", h));
            h = lin(c, m, b + ".mlp.down_proj", h);
            x = ggml_add(c, x, ggml_mul(c, h, m.get(b + ".layer_scale2.lambda1")));
            for (int l : kLayers)
                if (i + 1 == l) feats.push_back(layernorm(c, x, eps, m.get("norm.weight"), m.get("norm.bias")));
        }
        T* all = ggml_concat(c, ggml_concat(c, feats[0], feats[1], 0), ggml_concat(c, feats[2], feats[3], 0), 0);   // [4W, N]
        return { all };
    });
    if (ntok) *ntok = N;
    return out[0];
}

} // namespace d3v3
