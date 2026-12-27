// unimate.cpp — flan-t5's encoder and UniMate's denoiser (see unimate_net.h). Shapes follow upstream's
// unimate/models/denoiser/{base,graph_adaln}.py, blocks/{common,graph}.py and rope.py at b78c780.
#include "unimate_net.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace unimate {

// ------------------------------------------------------------------------------------------------ T5

int t5_bucket(int rel, int num_buckets, int max_distance) {
    int ret = 0;
    num_buckets /= 2;
    if (rel > 0) ret += num_buckets;
    int n = std::abs(rel);
    const int max_exact = num_buckets / 2;
    if (n < max_exact) return ret + n;
    int large = max_exact + (int)(std::log((float)n / max_exact) / std::log((float)max_distance / max_exact) * (num_buckets - max_exact));
    return ret + std::min(large, num_buckets - 1);
}

std::vector<float> t5_encode(const Model& t5, const std::vector<int32_t>& ids) {
    const int n = (int)ids.size();
    if (n == 0) return std::vector<float>(768, 0.0f);
    Graph G;
    ggml_context* c = G.c;
    std::vector<int32_t> buckets((size_t)n * n);
    for (int q = 0; q < n; ++q)
        for (int k = 0; k < n; ++k) buckets[(size_t)q * n + k] = t5_bucket(k - q);
    T* tok = G.input_i32(n, ids.data());
    T* bk = G.input_i32((int64_t)n * n, buckets.data());
    const int64_t D = t5.get("token_embd.weight")->ne[0];
    const int nh = 12, hd = (int)(D / nh);
    T* x = ggml_get_rows(c, t5.get("token_embd.weight"), tok);                        // [D, n]
    T* bias = ggml_get_rows(c, t5.get("enc.0.attn.rel_bias.weight"), bk);              // [nh, n*n]
    bias = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, bias, nh, n, n), 2, 0, 1, 3)); // [nk, nq, nh]
    bias = ggml_reshape_4d(c, bias, n, n, nh, 1);
    for (int l = 0; l < 12; ++l) {
        const std::string p = "enc." + std::to_string(l) + ".";
        T* h = rms(c, t5, p + "attn_norm.weight", x);
        auto heads = [&](const char* w) { return ggml_reshape_4d(c, mm(c, t5.get(p + "attn." + w + ".weight"), h), hd, nh, n, 1); };
        T* o = attention(c, heads("q"), heads("k"), heads("v"), 1.0f, bias);           // T5 doesn't scale the logits
        x = ggml_add(c, x, mm(c, t5.get(p + "attn.o.weight"), ggml_reshape_2d(c, o, D, n)));
        h = rms(c, t5, p + "ff_norm.weight", x);
        T* g = ggml_mul(c, gelu_tanh(c, mm(c, t5.get(p + "ff.wi_0.weight"), h)), mm(c, t5.get(p + "ff.wi_1.weight"), h));
        x = ggml_add(c, x, mm(c, t5.get(p + "ff.wo.weight"), g));
    }
    x = rms(c, t5, "enc.final_norm.weight", x);
    T* pooled = ggml_mean(c, ggml_cont(c, ggml_transpose(c, x)));                     // [1, D]
    G.outputs.push_back(pooled);
    return G.run(t5.backend)[0];
}

std::vector<float> timestep_freq(float t) {
    const int half = 128;
    std::vector<float> v(256);
    for (int i = 0; i < half; ++i) {
        const float f = std::exp(-std::log(10000.0f) * (float)i / half);
        v[i] = std::cos(t * f);
        v[half + i] = std::sin(t * f);
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ denoiser

static T* mlp2(ggml_context* c, const Model& m, const std::string& p, T* x) {
    return lin(c, m, p + ".2", ggml_silu(c, lin(c, m, p + ".0", x)));
}

// rotate_half then RoPE: x * cos + rotate_half(x) * sin over ne0 (cos/sin broadcast).
static T* rope_half(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t h = x->ne[0] / 2;
    T* x1 = ggml_cont(c, ggml_view_4d(c, x, h, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], 0));
    T* x2 = ggml_cont(c, ggml_view_4d(c, x, h, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], h * x->nb[0]));
    T* rot = ggml_concat(c, ggml_neg(c, x2), x1, 0);
    return ggml_add(c, ggml_mul(c, x, cos), ggml_mul(c, rot, sin));
}

// A [rows*k, B] vector's k-th chunk as [rows, 1, 1, B] (adaLN shift / scale / gate broadcast over joints and frames).
static T* chunk4(ggml_context* c, T* mod, int64_t n, int k) {
    T* r = rows(c, mod, n, k);
    return ggml_reshape_4d(c, r, n, 1, 1, r->ne[1]);
}

struct Denoiser::Impl {
    Graph G;
    T* out = nullptr;
    std::vector<float> x, tfreq, cap, ptpos, spec;
    std::vector<int32_t> depth, pos_t;
};

Denoiser::Denoiser(const Model& m_, const Backend& be_, Skeleton sk_, int frames, float cfg_, std::vector<float> caption_)
    : m(m_), be(be_), sk(std::move(sk_)), F(frames), cfg(cfg_), caption(std::move(caption_)), impl(new Impl) {
    const int J = sk.J, F1 = F + 1, B = cfg > 1.0f ? 2 : 1;
    const int64_t D = 512, H = 8, hd = 64;
    if (J < 2) throw std::runtime_error("a skeleton needs at least two joints");
    Impl& s = *impl;
    ggml_context* c = s.G.c;
    s.x.assign((size_t)F * J * 12, 0.0f);
    s.tfreq.assign(256, 0.0f);
    s.cap.assign((size_t)768 * B, 0.0f);
    for (int i = 0; i < 768; ++i) s.cap[i] = caption[i];   // column 0: the caption; column 1: unconditional (zeros)
    s.ptpos = sk.tpos;
    for (int j = 0; j < J; ++j)
        if (sk.parents[j] >= 0)
            for (int d = 0; d < 12; ++d) s.ptpos[(size_t)j * 12 + d] = sk.tpos[(size_t)sk.parents[j] * 12 + d];
    s.depth = sk.depth;
    for (auto& d : s.depth) d = std::min(d, 20);
    s.pos_t.resize(F1);
    for (int i = 0; i < F1; ++i) s.pos_t[i] = i;
    s.spec = sk.spectral;

    T* xin = s.G.input_f32({ 12, J, F }, s.x.data());
    T* tf = s.G.input_f32({ 256 }, s.tfreq.data());
    T* cap = s.G.input_f32({ 768, B }, s.cap.data());
    T* tpos = s.G.input_f32({ 12, J }, sk.tpos.data());
    T* ptpos = s.G.input_f32({ 12, J }, s.ptpos.data());
    T* depth = s.G.input_i32(J, s.depth.data());
    T* names = s.G.input_f32({ 768, J }, sk.names.data());
    T* rel = s.G.input_i32((int64_t)J * J, sk.relation.data());
    T* dist = s.G.input_i32((int64_t)J * J, sk.distance.data());
    T* spec = s.G.input_f32({ 1, 8 * (int64_t)J }, s.spec.data());
    T* post = s.G.input_i32(F1, s.pos_t.data());

    auto view_j = [&](T* t, int64_t j0, int64_t nj) {   // joints [j0, j0+nj) of a [C, J, ...] tensor, contiguous
        return ggml_cont(c, ggml_view_4d(c, t, t->ne[0], nj, t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], j0 * t->nb[1]));
    };

    // --- input layer: the motion tokens and the rest-pose (tpos) frame in front of them
    T* x4 = ggml_reshape_4d(c, xin, 12, J, F, 1);
    if (B == 2) x4 = ggml_concat(c, x4, x4, 3);
    T* xe = ggml_concat(c, mlp2(c, m, "dn.input_layer.root_x_embedder", view_j(x4, 0, 1)),
                        mlp2(c, m, "dn.input_layer.joint_x_embedder", view_j(x4, 1, J - 1)), 1);      // [D, J, F, B]
    T* t_root = mlp2(c, m, "dn.input_layer.root_tpos_embedder", view_j(tpos, 0, 1));
    T* t_j = mlp2(c, m, "dn.input_layer.joint_tpos_embedder", view_j(tpos, 1, J - 1));
    T* t_p = mlp2(c, m, "dn.input_layer.parent_tpos_embedder", view_j(ptpos, 1, J - 1));
    T* t_fused = mlp2(c, m, "dn.input_layer.tpos_fuse", ggml_concat(c, t_j, t_p, 0));
    T* tpos_emb = ggml_concat(c, t_root, t_fused, 1);                                                  // [D, J]
    T* tp4 = ggml_reshape_4d(c, tpos_emb, D, J, 1, 1);
    if (B == 2) tp4 = ggml_concat(c, tp4, tp4, 3);
    T* X = ggml_concat(c, tp4, xe, 2);                                                                 // [D, J, F1, B]

    // --- adaLN driver y: timestep + caption + the pooled rest pose
    T* y = ggml_add(c, lin(c, m, "dn.cond_embedder", cap), mlp2(c, m, "dn.time_embedder.mlp", tf));     // [D, B]
    {
        const std::string p = "dn.tpos_pool.pool.";
        T* q0 = ggml_reshape_3d(c, m.get(p + "queries"), D, 4, 1);
        T* kv = ggml_reshape_3d(c, rms(c, m, p + "norm_kv.weight", tpos_emb), D, J, 1);
        T* q = ggml_add(c, q0, torch_mha(c, m, p + "cross_attn", rms(c, m, p + "norm_q.weight", q0), kv, kv, 4));
        q = ggml_add(c, q, lin(c, m, p + "ffn.w3", swiglu(c, lin(c, m, p + "ffn.w12", rms(c, m, p + "norm_ff.weight", q)))));
        T* pooled = ggml_reshape_1d(c, ggml_mean(c, ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, q, D, 4)))), D);
        y = ggml_add(c, y, lin(c, m, "dn.tpos_pool.pool.out_proj", rms(c, m, p + "norm_out.weight", pooled)));
    }
    T* sy = ggml_silu(c, y);

    // --- token embeddings: kinematic depth and joint label
    T* tok = ggml_add(c, ggml_get_rows(c, m.get("dn.depth_embedding.weight"), depth), lin(c, m, "dn.joint_name_embedder", names));
    X = ggml_add(c, X, tok);

    // --- spectral RoPE angles (SignNet, shared by every block): [hd, 1, J, 1]
    T *cosj, *sinj;
    {
        const std::string p = "dn.rope_j.spectral_encoder.";
        auto phi = [&](T* v) { return lin(c, m, p + "phi.2", ggml_gelu_erf(c, lin(c, m, p + "phi.0", v))); };
        T* h = ggml_add(c, phi(spec), phi(ggml_neg(c, spec)));                 // [64, 8J]
        h = ggml_reshape_2d(c, h, 64 * 8, J);
        T* ang = lin(c, m, p + "rho.2", ggml_gelu_erf(c, lin(c, m, p + "rho.0", h)));   // [32, J]
        ang = ggml_concat(c, ang, ang, 0);                                      // [64, J]
        cosj = ggml_reshape_4d(c, ggml_cos(c, ang), hd, 1, J, 1);
        sinj = ggml_reshape_4d(c, ggml_sin(c, ang), hd, 1, J, 1);
    }

    for (int l = 0; l < 10; ++l) {
        const std::string p = "dn.transformer_blocks." + std::to_string(l) + ".";
        T* mod = lin(c, m, p + "adaLN_modulation.1", sy);                       // [9D, B]
        auto ch = [&](int k) { return chunk4(c, mod, D, k); };

        // spatial attention over the joints of each frame, with the graph bias
        T* gb;
        {
            T* de = ggml_mul(c, lin(c, m, p + "s_attn.graph_dist_proj", ggml_get_rows(c, m.get(p + "s_attn.graph_dist_embedding.weight"), dist)),
                             m.get(p + "s_attn.graph_dist_scale"));
            T* re = ggml_mul(c, lin(c, m, p + "s_attn.graph_rel_proj", ggml_get_rows(c, m.get(p + "s_attn.graph_rel_embedding.weight"), rel)),
                             m.get(p + "s_attn.graph_rel_scale"));
            gb = ggml_reshape_3d(c, ggml_add(c, de, re), H, J, J);              // [H, key, query]
            gb = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, gb, 2, 0, 1, 3)), J, J, H, 1);
        }
        {
            T* xs = modulate(c, rms(c, m, p + "norm_s.weight", X), ch(0), ch(1));
            T* qkv = lin(c, m, p + "s_attn.qkv", xs);                            // [3D, J, F1, B]
            auto part = [&](int k) { return ggml_reshape_4d(c, rows(c, qkv, D, k), hd, H, J, (int64_t)F1 * B); };
            T* q = rope_half(c, rms(c, m, p + "s_attn.q_norm.weight", part(0)), cosj, sinj);
            T* k = rope_half(c, rms(c, m, p + "s_attn.k_norm.weight", part(1)), cosj, sinj);
            T* o = attention(c, q, k, part(2), 1.0f / std::sqrt((float)hd), gb); // [D, J, F1*B]
            o = lin(c, m, p + "s_attn.proj", ggml_reshape_4d(c, o, D, J, F1, B));
            X = ggml_add(c, X, ggml_mul(c, o, ch(2)));
        }
        // temporal attention over the frames of each joint, sinusoidal RoPE (base 200: 8·61/π rounded up to 100s)
        {
            T* xt = modulate(c, rms(c, m, p + "norm_t.weight", X), ch(3), ch(4));
            T* qkv = lin(c, m, p + "t_attn.qkv", xt);
            auto part = [&](int k) {
                T* r = ggml_cont(c, ggml_permute(c, rows(c, qkv, D, k), 0, 2, 1, 3));   // [D, F1, J, B]
                return ggml_reshape_4d(c, r, hd, H, F1, (int64_t)J * B);
            };
            auto rope_t = [&](T* t) { return ggml_rope_ext(c, t, post, nullptr, (int)hd, GGML_ROPE_TYPE_NEOX, 0, 200.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); };
            T* q = rope_t(rms(c, m, p + "t_attn.q_norm.weight", part(0)));
            T* k = rope_t(rms(c, m, p + "t_attn.k_norm.weight", part(1)));
            T* o = attention(c, q, k, part(2), 1.0f / std::sqrt((float)hd));      // [D, F1, J*B]
            o = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, o, D, F1, J, B), 0, 2, 1, 3));   // [D, J, F1, B]
            o = lin(c, m, p + "t_attn.proj", o);
            X = ggml_add(c, X, ggml_mul(c, o, ch(5)));
        }
        // SwiGLU MLP
        {
            T* xm = modulate(c, rms(c, m, p + "norm_mlp.weight", X), ch(6), ch(7));
            T* h = lin(c, m, p + "mlp.w3", swiglu(c, lin(c, m, p + "mlp.w12", xm)));
            X = ggml_add(c, X, ggml_mul(c, h, ch(8)));
        }
    }

    // --- final layer (frame-wise, so the rest-pose frame is dropped first)
    T* Xm = ggml_cont(c, ggml_view_4d(c, X, D, J, F, B, X->nb[1], X->nb[2], X->nb[3], X->nb[2]));
    T* fmod = lin(c, m, "dn.final_layer.adaLN_modulation.1", sy);              // [2D, B]
    T* xf = modulate(c, rms(c, m, "dn.final_layer.norm_final.weight", Xm), chunk4(c, fmod, D, 0), chunk4(c, fmod, D, 1));
    T* root = ggml_reshape_3d(c, view_j(xf, 0, 1), D, 1, (int64_t)F * B);
    T* joints = ggml_reshape_3d(c, view_j(xf, 1, J - 1), D, J - 1, (int64_t)F * B);
    T* agg = torch_mha(c, m, "dn.final_layer.root_cross_attn", rms(c, m, "dn.final_layer.root_cross_norm_q.weight", root),
                       rms(c, m, "dn.final_layer.root_cross_norm_kv.weight", joints), joints, 4);
    root = ggml_add(c, root, agg);
    T* o = ggml_concat(c, mlp2(c, m, "dn.final_layer.root_out", root), mlp2(c, m, "dn.final_layer.joint_out", joints), 1);   // [12, J, F*B]
    o = ggml_reshape_4d(c, o, 12, J, F, B);
    if (B == 2) {
        T* oc = ggml_view_3d(c, o, 12, J, F, o->nb[1], o->nb[2], 0);
        T* ou = ggml_view_3d(c, o, 12, J, F, o->nb[1], o->nb[2], o->nb[3]);
        o = ggml_add(c, ggml_scale(c, ggml_sub(c, oc, ou), cfg), ou);
    }
    s.out = ggml_cont(c, o);
    s.G.outputs.push_back(s.out);
}

Denoiser::~Denoiser() = default;

std::vector<float> Denoiser::velocity(const std::vector<float>& x, float t) {
    Impl& s = *impl;
    if (x.size() != s.x.size()) throw std::runtime_error("velocity: wrong input size");
    // The graph's inputs point at these buffers: copy into them, never reassign.
    std::copy(x.begin(), x.end(), s.x.begin());
    const std::vector<float> f = timestep_freq(t);
    std::copy(f.begin(), f.end(), s.tfreq.begin());
    ++evaluations;
    return s.G.run(be)[0];
}

} // namespace unimate
