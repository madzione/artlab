// lato2.cpp — LATO.2's networks (see lato2_net.h). Module names in comments are upstream's (models/*.py).
#include "lato2_net.h"

#include "trellis_model.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lato2 {

static T* mlp(ggml_context* c, const Model& m, const std::string& p, T* x) {   // Linear, GELU(tanh), Linear
    return lin(c, m, p + ".2", ggml_gelu(c, lin(c, m, p + ".0", x)));
}

static T* heads(ggml_context* c, T* x, int hd) { return ggml_reshape_3d(c, x, hd, x->ne[0] / hd, x->ne[1]); }

static float logit(float p) { return std::log(p / (1.0f - p)); }

// Graph inputs keep a pointer to their host buffer: copy new values in, never replace the vector.
static void fill(std::vector<float>& dst, const std::vector<float>& src) {
    if (dst.size() != src.size()) throw std::logic_error("graph input of the wrong size");
    std::copy(src.begin(), src.end(), dst.begin());
}

// ------------------------------------------------------------------------------------------------ DINOv2

// HF Dinov2WithRegisters: [cls | patches] + position embeddings, then the 4 register tokens after cls; 24 pre-norm
// layers with layer scale; LATO.2 takes the tokens BEFORE the final LayerNorm and applies its own, without affine.
std::vector<float> dino_encode(const Model& m, const uint8_t* rgb) {
    const int S = kDinoSize, G = S / 14, N = G * G + 1;
    static const float mean[3] = { 0.485f, 0.456f, 0.406f }, stdv[3] = { 0.229f, 0.224f, 0.225f };
    std::vector<float> chw((size_t)3 * S * S);
    for (int ch = 0; ch < 3; ++ch)
        for (int i = 0; i < S * S; ++i) chw[(size_t)ch * S * S + i] = (rgb[(size_t)i * 3 + ch] / 255.0f - mean[ch]) / stdv[ch];
    const std::vector<float> pos = trellis::tensor_to_f32(m.get("embeddings.position_embeddings"));
    if (pos.size() != (size_t)N * 1024) throw std::runtime_error("dinov2: position table is not 37x37 (needs interpolation)");

    Graph g("lato2-dino");
    ggml_context* c = g.c;
    T* img = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1);
    ggml_set_input(img);
    g.inputs.push_back({ img, chw.data() });
    T* gpos = g.input_f32(1024, N, pos.data());
    T* pe = ggml_conv_2d(c, m.get("embeddings.patch_embeddings.projection.weight"), img, 14, 14, 0, 0, 1, 1);   // [G, G, 1024]
    pe = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3)), 1024, G * G);
    pe = ggml_add(c, pe, m.get("embeddings.patch_embeddings.projection.bias"));
    T* x = ggml_add(c, ggml_concat(c, ggml_reshape_2d(c, m.get("embeddings.cls_token"), 1024, 1), pe, 1), gpos);
    T* cls = ggml_cont(c, ggml_view_2d(c, x, 1024, 1, x->nb[1], 0));
    T* rest = ggml_cont(c, ggml_view_2d(c, x, 1024, G * G, x->nb[1], x->nb[1]));
    x = ggml_concat(c, ggml_concat(c, cls, ggml_reshape_2d(c, m.get("embeddings.register_tokens"), 1024, 4), 1), rest, 1);
    for (int i = 0; i < 24; ++i) {
        const std::string b = "encoder.layer." + std::to_string(i), a = b + ".attention.attention";
        T* y = ln_affine(c, m, b + ".norm1", x, 1e-6f);
        T* q = heads(c, lin(c, m, a + ".query", y), 64), * k = heads(c, lin(c, m, a + ".key", y), 64), * v = heads(c, lin(c, m, a + ".value", y), 64);
        y = lin(c, m, b + ".attention.output.dense", attention(c, q, k, v));
        x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale1.lambda1")));
        y = ln_affine(c, m, b + ".norm2", x, 1e-6f);
        y = lin(c, m, b + ".mlp.fc2", ggml_gelu_erf(c, lin(c, m, b + ".mlp.fc1", y)));
        x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale2.lambda1")));
    }
    g.outputs.push_back(ln(c, x, 1e-5f));
    return g.run(m)[0];
}

// ------------------------------------------------------------------------------------------------ V-Flow

// VertexSLatFlowModel: input_layer, t + vertex-count embedders, 12 ModulatedSparseTransformerCrossBlocks (own adaLN,
// RoPE then QK RMS norm in self-attention, affine norm2 before the cross-attention), LayerNorm, out_layer.
VFlow::VFlow(const Model& m, const std::vector<Coord>& coords) : m_(m) {
    const int64_t N = coords.size(), D = 768, HD = 64;
    x_.resize(N * kLatent);
    tf_.resize(256);
    df_.resize(256);
    cond_.resize((size_t)kDinoTokens * 1024);
    rope_tables(coords, HD, cos_, sin_);
    g_ = std::make_unique<Graph>("lato2-vflow");
    ggml_context* c = g_->c;
    T* x = g_->input_f32(kLatent, N, x_.data());
    T* tf = g_->input_f32(256, 0, tf_.data());
    T* df = g_->input_f32(256, 0, df_.data());
    T* cond = g_->input_f32(1024, kDinoTokens, cond_.data());
    T* cs = g_->input_f32(HD / 2, N, cos_.data());
    T* sn = g_->input_f32(HD / 2, N, sin_.data());
    auto embed = [&](const std::string& p, T* f) { return lin(c, m, p + ".mlp.2", ggml_silu(c, lin(c, m, p + ".mlp.0", f))); };
    T* st = ggml_silu(c, ggml_add(c, embed("vf.t_embedder", tf), embed("vf.density_embedder", df)));
    T* h = lin(c, m, "vf.input_layer", x);
    for (int i = 0; i < 12; ++i) {
        const std::string b = "vf.blocks." + std::to_string(i);
        T* mod = lin(c, m, b + ".adaLN_modulation.1", st);                       // shift/scale/gate msa, shift/scale/gate mlp
        T* y = modulate(c, ln(c, h, 1e-6f), chunk(c, mod, D, 0), chunk(c, mod, D, 1));
        T* qkv = lin(c, m, b + ".self_attn.to_qkv", y);
        T* q = rope(c, split_heads(c, qkv, HD, 12, 0), cs, sn);
        T* k = rope(c, split_heads(c, qkv, HD, 12, 1), cs, sn);
        q = ggml_mul(c, ggml_rms_norm(c, q, 1e-12f), deinterleave_gamma(c, m.get(b + ".self_attn.q_rms_norm.gamma")));
        k = ggml_mul(c, ggml_rms_norm(c, k, 1e-12f), deinterleave_gamma(c, m.get(b + ".self_attn.k_rms_norm.gamma")));
        y = lin(c, m, b + ".self_attn.to_out", attention(c, q, k, split_heads(c, qkv, HD, 12, 2)));
        h = ggml_add(c, h, ggml_mul(c, y, chunk(c, mod, D, 2)));
        y = ln_affine(c, m, b + ".norm2", h, 1e-6f);
        T* kv = lin(c, m, b + ".cross_attn.to_kv", cond);
        y = attention(c, heads(c, lin(c, m, b + ".cross_attn.to_q", y), HD), split_heads(c, kv, HD, 12, 0), split_heads(c, kv, HD, 12, 1));
        h = ggml_add(c, h, lin(c, m, b + ".cross_attn.to_out", y));
        y = modulate(c, ln(c, h, 1e-6f), chunk(c, mod, D, 3), chunk(c, mod, D, 4));
        h = ggml_add(c, h, ggml_mul(c, mlp(c, m, b + ".mlp.mlp", y), chunk(c, mod, D, 5)));
    }
    g_->outputs.push_back(lin(c, m, "vf.out_layer", ln(c, h, 1e-5f)));
}

VFlow::~VFlow() = default;

std::vector<float> VFlow::forward(const std::vector<float>& x, float t, float vertices, const std::vector<float>& cond) {
    // Copy into the buffers the graph reads (assigning a new vector would leave it pointing at freed memory).
    fill(x_, x);
    fill(tf_, timestep_freq(1000.0f * t));
    fill(df_, timestep_freq(vertices / (float)kMaxVertices * 1000.0f));   // compute_density: count / max_vertex_num · 1000
    fill(cond_, cond);
    return g_->run(m_)[0];
}

// ------------------------------------------------------------------------------------------------ V-VAE

// SparseTransformerCrossBlock (no affine norms) with full self-attention over `h` (RoPE when cos is given) and
// cross-attention to `ctx`.
static T* cross_block(ggml_context* c, const Model& m, const std::string& b, T* h, T* ctx, int hd, T* cs, T* sn) {
    T* qkv = lin(c, m, b + ".self_attn.to_qkv", ln(c, h, 1e-6f));
    const int nh = (int)(h->ne[0] / hd);
    T* q = split_heads(c, qkv, hd, nh, 0), * k = split_heads(c, qkv, hd, nh, 1);
    if (cs) { q = rope(c, q, cs, sn); k = rope(c, k, cs, sn); }
    h = ggml_add(c, h, lin(c, m, b + ".self_attn.to_out", attention(c, q, k, split_heads(c, qkv, hd, nh, 2))));
    T* kv = lin(c, m, b + ".cross_attn.to_kv", ctx);
    T* y = attention(c, heads(c, lin(c, m, b + ".cross_attn.to_q", ln(c, h, 1e-6f)), hd), split_heads(c, kv, hd, nh, 0), split_heads(c, kv, hd, nh, 1));
    h = ggml_add(c, h, lin(c, m, b + ".cross_attn.to_out", y));
    return ggml_add(c, h, mlp(c, m, b + ".mlp.mlp", ln(c, h, 1e-6f)));
}

// SparseSubdivide: each voxel's features repeated for its 8 children (child k = parent · 8 + k).
static T* subdivide(ggml_context* c, T* x) {
    const int64_t C = x->ne[0], M = x->ne[1];
    T* r = ggml_repeat(c, ggml_reshape_3d(c, x, C, 1, M), ggml_new_tensor_3d(c, GGML_TYPE_F32, C, 8, M));
    return ggml_reshape_2d(c, r, C, 8 * M);
}

static std::vector<Coord> children(const std::vector<Coord>& p) {
    std::vector<Coord> out;
    out.reserve(p.size() * 8);
    for (const Coord& q : p)
        for (int k = 0; k < 8; ++k) out.push_back({ 2 * q[0] + (k >> 2), 2 * q[1] + ((k >> 1) & 1), 2 * q[2] + (k & 1) });
    return out;
}

static std::vector<float> window_groups(const std::vector<Coord>& coords, int window, int shift) {
    std::vector<float> g(coords.size());
    for (size_t i = 0; i < coords.size(); ++i) {
        const Coord& q = coords[i];
        g[i] = (float)((((q[0] + shift) / window) * 64 + (q[1] + shift) / window) * 64 + (q[2] + shift) / window);
    }
    return g;
}

Vertices vvae_decode(const Model& m, const std::vector<Coord>& coords, const std::vector<float>& latent, float threshold, const Log& log) {
    const int64_t N = coords.size();
    const float cut = logit(threshold);

    // Latent expander: 8 swin blocks (window 8, shifted by 4 in odd blocks), RoPE, then the vertex-voxel head.
    std::vector<float> lat, prob;
    {
        std::vector<float> cs, sn;
        rope_tables(coords, 64, cs, sn);
        const std::vector<float> g0 = window_groups(coords, 8, 0), g4 = window_groups(coords, 8, 4);
        Graph g("lato2-vvae-expander");
        ggml_context* c = g.c;
        T* x = g.input_f32(kLatent, N, latent.data());
        T* tc = g.input_f32(32, N, cs.data()), * ts = g.input_f32(32, N, sn.data());
        T* w0 = g.input_f32(N, 0, g0.data()), * w4 = g.input_f32(N, 0, g4.data());
        T* h = lin(c, m, "vv.latent_expander.input_layer", x);
        for (int i = 0; i < 8; ++i) {
            const std::string b = "vv.latent_expander.blocks." + std::to_string(i);
            T* w = i % 2 ? w4 : w0;
            T* qkv = lin(c, m, b + ".attn.to_qkv", ln(c, h, 1e-6f));
            T* q = rope(c, split_heads(c, qkv, 64, 8, 0), tc, ts), * k = rope(c, split_heads(c, qkv, 64, 8, 1), tc, ts);
            h = ggml_add(c, h, lin(c, m, b + ".attn.to_out", attention(c, q, k, split_heads(c, qkv, 64, 8, 2), w, w)));
            h = ggml_add(c, h, mlp(c, m, b + ".mlp.mlp", ln(c, h, 1e-6f)));
        }
        g.outputs.push_back(h);
        g.outputs.push_back(mlp(c, m, "vv.vtx_pruning_head.mlp", h));
        auto r = g.run(m);
        lat = std::move(r[0]);
        prob = std::move(r[1]);
        debug_stats("expanded latent", lat);
        debug_stats("vertex-voxel logits", prob);
    }
    std::vector<int64_t> keep;
    for (int64_t i = 0; i < N; ++i) if (prob[i] >= cut) keep.push_back(i);
    if (keep.empty()) {                                                         // upstream forces the top 2
        std::vector<int64_t> idx(N);
        for (int64_t i = 0; i < N; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + std::min<int64_t>(2, N), idx.end(), [&](int64_t a, int64_t b) { return prob[a] > prob[b]; });
        keep.assign(idx.begin(), idx.begin() + std::min<int64_t>(2, N));
    }
    std::vector<Coord> cur;
    std::vector<float> feats;
    int64_t C = 512;
    for (int64_t i : keep) {
        cur.push_back(coords[i]);
        feats.insert(feats.end(), lat.begin() + i * C, lat.begin() + (i + 1) * C);
    }
    log("64: " + std::to_string(cur.size()) + " of " + std::to_string(N) + " voxels hold vertices");

    for (int lvl = 0; lvl < 4; ++lvl) {
        const std::string up = "vv.decoder_vtx." + std::to_string(lvl) + ".upsample";
        // SparseDecoderBlock: LayerNorm, then SparseDecoderUpsampleBlock (subdivide, convs, self-context cross
        // blocks with absolute positions, pruning head).
        const std::vector<Coord> kids = children(cur);
        const int64_t M = kids.size();
        if (M > 16 * kMaxVertices) throw std::runtime_error("vertex decode: " + std::to_string(cur.size()) + " cells at level " + std::to_string(lvl) + ", far above the 10,000-vertex limit");
        const std::vector<int32_t> nbr = nbr_submanifold(kids);
        const std::vector<float> ape = abs_pos_embed(kids, 512);
        std::vector<float> h_out, occ;
        int64_t Cout = 0;
        {
            Graph g("lato2-vvae-up");
            ggml_context* c = g.c;
            T* x = g.input_f32(C, (int64_t)cur.size(), feats.data());
            T* tn = g.input_i32((int64_t)nbr.size(), nbr.data());
            T* pe = g.input_f32(512, M, ape.data());
            if (lvl == 0) x = lin(c, m, "vv.vtx_proj", x);
            x = ln(c, x, 1e-5f);
            T* h = subdivide(c, ggml_silu(c, group_norm(c, m, up + ".act_layers.0", x, 32, 1e-5f)));
            h = gconv(c, m, up + ".out_layers.0.conv", h, tn, M);
            h = gconv(c, m, up + ".out_layers.3.conv", ggml_silu(c, group_norm(c, m, up + ".out_layers.1", h, 32, 1e-5f)), tn, M);
            T* xs = subdivide(c, x);
            h = ggml_add(c, h, m.has(up + ".skip_connection.conv.weight") ? lin(c, m, up + ".skip_connection.conv", xs) : xs);
            T* ctx = ggml_add(c, lin(c, m, up + ".proj_ctx", h), pe);
            T* hc = ggml_add(c, lin(c, m, up + ".ca.input_layer", h), pe);
            for (int j = 0; j < 4; ++j) hc = cross_block(c, m, up + ".ca.blocks." + std::to_string(j), hc, ctx, 64, nullptr, nullptr);
            h = lin(c, m, up + ".proj_out", hc);
            Cout = h->ne[0];
            g.outputs.push_back(h);
            g.outputs.push_back(mlp(c, m, up + ".pruning_head.mlp", h));
            auto r = g.run(m);
            h_out = std::move(r[0]);
            occ = std::move(r[1]);
            debug_stats("children logits", occ);
        }
        // Prune: keep children at sigmoid >= threshold, at least the best one of every 8.
        std::vector<Coord> next;
        std::vector<float> nf;
        for (int64_t p = 0; p < M / 8; ++p) {
            int best = 0, kept = 0;
            for (int k = 0; k < 8; ++k) {
                const int64_t i = p * 8 + k;
                if (occ[i] > occ[p * 8 + best]) best = k;
                if (occ[i] >= cut) { next.push_back(kids[i]); nf.insert(nf.end(), h_out.begin() + i * Cout, h_out.begin() + (i + 1) * Cout); ++kept; }
            }
            if (!kept) {
                const int64_t i = p * 8 + best;
                next.push_back(kids[i]);
                nf.insert(nf.end(), h_out.begin() + i * Cout, h_out.begin() + (i + 1) * Cout);
            }
        }
        // decoder_vtx_ca: full self-attention with RoPE on this level's cells, cross-attention to the 64³ latent.
        const std::string ca = "vv.decoder_vtx_ca." + std::to_string(lvl);
        const int64_t width = m.get(ca + ".input_layer.weight")->ne[1], hd = width / 8;
        std::vector<float> cs, sn;
        rope_tables(next, (int)hd, cs, sn);
        {
            Graph g("lato2-vvae-ca");
            ggml_context* c = g.c;
            T* x = g.input_f32(Cout, (int64_t)next.size(), nf.data());
            T* lt = g.input_f32(kLatent, N, latent.data());
            T* tc = g.input_f32(hd / 2, (int64_t)next.size(), cs.data()), * ts = g.input_f32(hd / 2, (int64_t)next.size(), sn.data());
            T* ctx = lin(c, m, "vv.latent_proj." + std::to_string(lvl), lt);
            T* h = lin(c, m, ca + ".input_layer", x);
            for (int j = 0; j < 4; ++j) h = cross_block(c, m, ca + ".blocks." + std::to_string(j), h, ctx, (int)hd, tc, ts);
            g.outputs.push_back(h);
            feats = std::move(g.run(m)[0]);
        }
        C = width;
        cur = std::move(next);
        log(std::to_string(128 << lvl) + ": " + std::to_string(cur.size()) + " vertex cells of " + std::to_string(M) + " children");
    }

    Vertices out;
    out.cells = cur;
    {
        Graph g("lato2-offsets");
        T* x = g.input_f32(C, (int64_t)cur.size(), feats.data());
        g.outputs.push_back(ggml_tanh(g.c, mlp(g.c, m, "oh.mlp", x)));
        const std::vector<float> o = g.run(m)[0];
        out.offsets.resize(cur.size());
        for (size_t i = 0; i < cur.size(); ++i) out.offsets[i] = { o[i * 3], o[i * 3 + 1], o[i * 3 + 2] };
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ voxel encoder

static std::vector<float> sincos_1d(int n, int dim) {   // [n * dim]: [sin(p·ω) | cos(p·ω)], ω = 1 / 10000^(j / (dim/2))
    std::vector<float> out((size_t)n * dim);
    const int h = dim / 2;
    for (int p = 0; p < n; ++p)
        for (int j = 0; j < h; ++j) {
            const double w = 1.0 / std::pow(10000.0, (double)j / h);
            out[(size_t)p * dim + j] = (float)std::sin(p * w);
            out[(size_t)p * dim + h + j] = (float)std::cos(p * w);
        }
    return out;
}

// VoxelFieldConditioner: stem conv + 3 levels of (3 res blocks, stride-2 conv) + 3 tail res blocks + 1x1 proj, with
// GroupNorm(8) everywhere; then the 3D sin/cos table (84 channels per axis, 4 zeros).
std::vector<float> voxel_encode(const Model& m, const std::vector<Coord>& active) {
    const int R = 64;
    std::vector<float> field((size_t)R * R * R, 0.0f);
    for (const Coord& q : active) field[((size_t)q[0] * R + q[1]) * R + q[2]] = 1.0f;
    std::vector<std::vector<int32_t>> same = { nbr_dense(64), nbr_dense(32), nbr_dense(16), nbr_dense(8) };
    std::vector<std::vector<int32_t>> down = { nbr_dense_stride2(64), nbr_dense_stride2(32), nbr_dense_stride2(16) };
    Graph g("lato2-voxel-encoder");
    ggml_context* c = g.c;
    T* x = g.input_f32(1, (int64_t)field.size(), field.data());
    std::vector<T*> ts, td;
    for (auto& t : same) ts.push_back(g.input_i32((int64_t)t.size(), t.data()));
    for (auto& t : down) td.push_back(g.input_i32((int64_t)t.size(), t.data()));
    auto gn_silu = [&](const std::string& p, T* h) { return ggml_silu(c, group_norm(c, m, p, h, 8, 1e-5f)); };
    auto res_block = [&](const std::string& p, T* h, int lvl) {
        const int64_t n = (int64_t)same[lvl].size() / 27;
        T* y = gconv(c, m, p + ".block.2", gn_silu(p + ".block.0", h), ts[lvl], n);
        y = gconv(c, m, p + ".block.5", gn_silu(p + ".block.3", y), ts[lvl], n);
        return ggml_add(c, h, y);
    };
    T* h = gn_silu("ve.stem.1", gconv(c, m, "ve.stem.0", x, ts[0], (int64_t)field.size()));
    for (int l = 0; l < 3; ++l) {
        const std::string b = "ve.down_blocks." + std::to_string(l) + ".net.";
        for (int r = 0; r < 3; ++r) h = res_block(b + std::to_string(r), h, l);
        h = gn_silu(b + "4", gconv(c, m, b + "3", h, td[l], (int64_t)down[l].size() / 27));
    }
    for (int r = 0; r < 3; ++r) h = res_block("ve.tail_blocks." + std::to_string(r), h, 3);
    g.outputs.push_back(lin(c, m, "ve.proj", h));                                // [256, 512]
    std::vector<float> tok = g.run(m)[0];
    const std::vector<float> e = sincos_1d(8, 84);
    for (int d = 0; d < 8; ++d)
        for (int hh = 0; hh < 8; ++hh)
            for (int w = 0; w < 8; ++w) {
                float* t = &tok[((size_t)(d * 8 + hh) * 8 + w) * 256];
                for (int j = 0; j < 84; ++j) {
                    t[j] += e[d * 84 + j];
                    t[84 + j] += e[hh * 84 + j];
                    t[168 + j] += e[w * 84 + j];
                }
            }
    return tok;
}

// ------------------------------------------------------------------------------------------------ T-Flow

// TopologySiTFlow: input_proj(z) + 1D sin/cos by vertex index + coord MLP; 16 blocks with 7-chunk adaLN, QK RMS norm
// then RoPE (vertex cells), cross-attention to the projected voxel tokens; adaLN final layer.
TFlow::TFlow(const Model& m, const std::vector<Coord>& cells, const std::vector<float>& voxel_tokens) : m_(m) {
    const int64_t N = cells.size(), D = 768, HD = 64;
    if (N > kMaxVertices) throw std::runtime_error("T-Flow: more than 10,000 vertices");
    z_.resize(N * kZ);
    tf_.resize(256);
    coords_.resize(N * 3);
    for (int64_t i = 0; i < N; ++i)
        for (int a = 0; a < 3; ++a) coords_[i * 3 + a] = (cells[i][a] + 0.5f) / 1024.0f * 2.0f - 1.0f;
    pos_ = sincos_1d((int)N, (int)D);
    cond_ = voxel_tokens;
    rope_tables(cells, HD, cos_, sin_);
    g_ = std::make_unique<Graph>("lato2-tflow");
    ggml_context* c = g_->c;
    T* z = g_->input_f32(kZ, N, z_.data());
    T* tf = g_->input_f32(256, 0, tf_.data());
    T* xyz = g_->input_f32(3, N, coords_.data());
    T* pos = g_->input_f32(D, N, pos_.data());
    T* cond = g_->input_f32(256, 512, cond_.data());
    T* cs = g_->input_f32(HD / 2, N, cos_.data()), * sn = g_->input_f32(HD / 2, N, sin_.data());
    T* h = ggml_add(c, ggml_add(c, lin(c, m, "tf.input_proj", z), pos), lin(c, m, "tf.coord_embed.2", ggml_silu(c, lin(c, m, "tf.coord_embed.0", xyz))));
    T* st = ggml_silu(c, lin(c, m, "tf.t_embedder.mlp.2", ggml_silu(c, lin(c, m, "tf.t_embedder.mlp.0", tf))));
    T* ce = lin(c, m, "tf.cond_proj.2", ggml_silu(c, lin(c, m, "tf.cond_proj.0", cond)));   // [768, 512]
    auto rms = [&](T* x, const std::string& w) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-5f), m.get(w)); };
    for (int i = 0; i < 16; ++i) {
        const std::string b = "tf.blocks." + std::to_string(i);
        T* mod = lin(c, m, b + ".adaLN_modulation.1", st);   // shift/scale/gate msa, gate mca, shift/scale/gate mlp
        T* qkv = lin(c, m, b + ".qkv", modulate(c, ln(c, h, 1e-6f), chunk(c, mod, D, 0), chunk(c, mod, D, 1)));
        T* q = rope(c, rms(split_heads(c, qkv, HD, 12, 0), b + ".norm_q.weight"), cs, sn);
        T* k = rope(c, rms(split_heads(c, qkv, HD, 12, 1), b + ".norm_k.weight"), cs, sn);
        h = ggml_add(c, h, ggml_mul(c, lin(c, m, b + ".proj_out", attention(c, q, k, split_heads(c, qkv, HD, 12, 2))), chunk(c, mod, D, 2)));
        T* kv = lin(c, m, b + ".kv_ca", ce);
        q = rms(heads(c, lin(c, m, b + ".q_ca", ln(c, h, 1e-6f)), HD), b + ".norm_q_ca.weight");
        k = rms(split_heads(c, kv, HD, 12, 0), b + ".norm_k_ca.weight");
        h = ggml_add(c, h, ggml_mul(c, lin(c, m, b + ".proj_ca_out", attention(c, q, k, split_heads(c, kv, HD, 12, 1))), chunk(c, mod, D, 3)));
        T* y = modulate(c, ln(c, h, 1e-6f), chunk(c, mod, D, 4), chunk(c, mod, D, 5));
        h = ggml_add(c, h, ggml_mul(c, lin(c, m, b + ".mlp.2", ggml_gelu(c, lin(c, m, b + ".mlp.0", y))), chunk(c, mod, D, 6)));
    }
    T* fm = lin(c, m, "tf.final_layer.adaLN_modulation.1", st);
    g_->outputs.push_back(lin(c, m, "tf.final_layer.linear", modulate(c, ln(c, h, 1e-6f), chunk(c, fm, D, 0), chunk(c, fm, D, 1))));
}

TFlow::~TFlow() = default;

std::vector<float> TFlow::forward(const std::vector<float>& z, float t) {
    fill(z_, z);
    fill(tf_, timestep_freq(t));
    return g_->run(m_)[0];
}

// ------------------------------------------------------------------------------------------------ T-VAE

// TopologyDecoderHybrid (2 stages of a graph block without adjacency + 3 blocks, no RoPE) and 8 connection blocks
// with RoPE: pre-norm blocks with learned per-channel gates. Then TopologyConnectionPredictor on every pair.
std::vector<std::array<uint32_t, 2>> tvae_edges(const Model& m, const std::vector<Coord>& cells, const std::vector<float>& z, float threshold) {
    const int64_t N = cells.size(), HD = 96;
    std::vector<float> cs, sn;
    rope_tables(cells, HD, cs, sn);
    std::vector<float> feats;
    {
        Graph g("lato2-tvae");
        ggml_context* c = g.c;
        T* x = g.input_f32(kZ, N, z.data());
        T* tc = g.input_f32(HD / 2, N, cs.data()), * ts = g.input_f32(HD / 2, N, sn.data());
        auto block = [&](const std::string& b, T* h, bool with_rope) {
            T* qkv = lin(c, m, b + ".qkv", ln(c, h, 1e-6f));
            T* q = split_heads(c, qkv, HD, 8, 0), * k = split_heads(c, qkv, HD, 8, 1);
            if (with_rope) { q = rope(c, q, tc, ts); k = rope(c, k, tc, ts); }
            h = ggml_add(c, h, ggml_mul(c, lin(c, m, b + ".proj_out", attention(c, q, k, split_heads(c, qkv, HD, 8, 2))), m.get(b + ".scale_msa")));
            return ggml_add(c, h, ggml_mul(c, lin(c, m, b + ".ffn.2", ggml_gelu(c, lin(c, m, b + ".ffn.0", ln(c, h, 1e-6f)))), m.get(b + ".scale_mlp")));
        };
        T* h = lin(c, m, "tv.decoder.input_proj", x);
        for (int s = 0; s < 2; ++s) {
            const std::string st = "tv.decoder.backbone.stages." + std::to_string(s);
            h = block(st + ".graph_block", h, false);
            for (int j = 0; j < 3; ++j) h = block(st + ".flash_blocks." + std::to_string(j), h, false);
        }
        for (int j = 0; j < 8; ++j) h = block("tv.connection_transformer_blocks." + std::to_string(j), h, true);
        g.outputs.push_back(h);
        feats = std::move(g.run(m)[0]);
    }

    // logit(u, v) = ½·(w2·gelu(P_u + Q_v) + w2·gelu(P_v + Q_u)) + b2, with P = W[:, :768]·f + b1 and Q = W[:, 768:]·f
    // (the first Linear on cat(f_u, f_v) splits into two per-vertex products). Rows u in chunks, columns v >= u0.
    std::vector<std::array<uint32_t, 2>> edges;
    const int64_t D = 768, H = 256;
    int64_t nu = std::max<int64_t>(1, (256ll << 20) / (H * N * 4));
    nu = std::min(nu, N);
    for (int64_t g0 = 0; g0 < N; ) {
        Graph g("lato2-pairs");
        ggml_context* c = g.c;
        T* f = g.input_f32(D, N, feats.data());
        T* W = m.get("tv.connection_predictor.mlp.0.weight");                    // ne [1536, 256]
        T* Wa = ggml_cont(c, ggml_view_2d(c, W, D, H, W->nb[1], 0));
        T* Wb = ggml_cont(c, ggml_view_2d(c, W, D, H, W->nb[1], D * ggml_element_size(W)));
        T* P = ggml_add(c, ggml_mul_mat(c, Wa, f), m.get("tv.connection_predictor.mlp.0.bias"));   // [256, N]
        T* Q = ggml_mul_mat(c, Wb, f);
        T* w2 = m.get("tv.connection_predictor.mlp.2.weight");                   // ne [256, 1]
        T* b2 = m.get("tv.connection_predictor.mlp.2.bias");
        std::vector<std::pair<int64_t, int64_t>> spans;                          // (u0, rows) per output
        // A graph per ~64 row chunks keeps the outputs on the device bounded.
        for (int k = 0; k < 64 && g0 < N; ++k) {
            const int64_t u0 = g0, n = std::min(nu, N - g0), Lv = N - u0;
            g0 += n;
            T* Pu = ggml_view_3d(c, P, H, 1, n, P->nb[1], P->nb[1], u0 * P->nb[1]);
            T* Qu = ggml_view_3d(c, Q, H, 1, n, Q->nb[1], Q->nb[1], u0 * Q->nb[1]);
            T* Pv = ggml_view_3d(c, P, H, Lv, 1, P->nb[1], P->nb[1] * Lv, u0 * P->nb[1]);
            T* Qv = ggml_view_3d(c, Q, H, Lv, 1, Q->nb[1], Q->nb[1] * Lv, u0 * Q->nb[1]);
            T* tmpl = ggml_new_tensor_3d(c, GGML_TYPE_F32, H, Lv, n);
            T* s1 = ggml_mul_mat(c, w2, ggml_gelu_erf(c, ggml_add(c, ggml_repeat(c, Qv, tmpl), Pu)));   // [1, Lv, n]
            T* s2 = ggml_mul_mat(c, w2, ggml_gelu_erf(c, ggml_add(c, ggml_repeat(c, Pv, tmpl), Qu)));
            g.outputs.push_back(ggml_add(c, ggml_scale(c, ggml_add(c, s1, s2), 0.5f), b2));
            spans.push_back({ u0, n });
        }
        auto r = g.run(m);
        for (size_t k = 0; k < spans.size(); ++k) {
            const auto [u0, n] = spans[k];
            const int64_t Lv = N - u0;
            for (int64_t a = 0; a < n; ++a)
                for (int64_t b = 0; b < Lv; ++b) {
                    const int64_t u = u0 + a, v = u0 + b;
                    if (v > u && r[k][a * Lv + b] > threshold) edges.push_back({ (uint32_t)u, (uint32_t)v });
                }
        }
    }
    return edges;
}

} // namespace lato2
