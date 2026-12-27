// hi3d.cpp — Hi3D v1.0 sparse flow transformer (see hi3d_flow.h). Apache-2.0, ports Hi3D (Hi3D Open License 1.0).
#include "hi3d_flow.h"

#include "hi3d_decoder.h"
#include "sparse.h"
#include "trellis_model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace hi3d {
using T = ggml_tensor;
using trellis::Model;

namespace {

constexpr int kModel = 2112, kHeads = 22, kHeadDim = 96, kCond = 2048, kLatent = 32;

T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* layernorm(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

int64_t key(int x, int y, int z) { return ((int64_t)(x + 1) << 42) | ((int64_t)(y + 1) << 21) | (int64_t)(z + 1); }

} // namespace

void rope_tables(const std::vector<std::array<int, 3>>& coords, int head_dim, std::vector<float>& rcos,
                 std::vector<float>& rsin) {
    const int half = head_dim / 2, fd = head_dim / 3 / 2;   // 48 pairs, 16 frequencies per axis
    std::vector<double> freqs(fd);
    for (int j = 0; j < fd; ++j) freqs[j] = 1.0 / std::pow(10000.0, (double)j / fd);
    int max_len = 0;
    for (auto& c : coords) max_len = std::max({ max_len, c[0], c[1], c[2] });
    if (max_len >= 64) {                                     // RotaryPositionEmbedder._update_freqs
        const double train = 64, infer = (64 + max_len) / 2, threshold = 24;
        for (auto& f : freqs) {
            const double wl = f * train / (2 * M_PI);
            double ratio = (wl - 1) / (threshold - 1);
            ratio = ratio + (1 - ratio) * train / infer;
            if (wl > threshold) ratio = 1.0;
            if (wl < 1) ratio = train / infer;
            f *= ratio;
        }
    }
    rcos.assign(coords.size() * half, 1.f);
    rsin.assign(coords.size() * half, 0.f);                 // pairs past 3*fd (none for 96) stay unrotated
    for (size_t t = 0; t < coords.size(); ++t)
        for (int a = 0; a < 3; ++a)
            for (int j = 0; j < fd; ++j) {
                const double ang = coords[t][a] * freqs[j];
                rcos[t * half + a * fd + j] = (float)std::cos(ang);
                rsin[t * half + a * fd + j] = (float)std::sin(ang);
            }
}

Flow::Flow(const Model& m, const std::vector<std::array<int, 3>>& coords, int n_cond) : m_(m), Lc_(n_cond) {
    N_ = (int)coords.size();
    p_.n_blocks = 24; p_.n_heads = kHeads; p_.head_dim = kHeadDim; p_.d_model = kModel; p_.d_mlp = 4 * kModel;
    p_.d_cond = kCond; p_.in_ch = kLatent; p_.out_ch = kLatent; p_.ln_eps = 1e-6f; p_.rms_eps = 1e-12f;
    p_.rope_before_qk_norm = true;
    while (m.has("blocks." + std::to_string(p_.n_blocks) + ".modulation")) ++p_.n_blocks;   // (always 24 upstream)

    // ---- coords of the 2x downsample (SparseDownsample: floor(c / 2), features averaged) ----
    std::unordered_map<int64_t, int> coarse_of;
    std::vector<std::array<int, 3>> coarse;
    parent_h_.resize(N_);
    for (int i = 0; i < N_; ++i) {
        const auto& c = coords[i];
        const int64_t k = key(c[0] >> 1, c[1] >> 1, c[2] >> 1);
        auto it = coarse_of.find(k);
        if (it == coarse_of.end()) {
            it = coarse_of.emplace(k, (int)coarse.size()).first;
            coarse.push_back({ c[0] >> 1, c[1] >> 1, c[2] >> 1 });
        }
        parent_h_[i] = it->second;
    }
    Nc_ = (int)coarse.size();
    child_h_.assign((size_t)8 * Nc_, N_);                   // sentinel N = the zero row
    std::vector<int> count(Nc_, 0);
    for (int i = 0; i < N_; ++i) {
        const auto& c = coords[i];
        const int slot = (c[0] & 1) * 4 + (c[1] & 1) * 2 + (c[2] & 1);
        child_h_[(size_t)slot * Nc_ + parent_h_[i]] = i;
        count[parent_h_[i]]++;
    }
    inv_cnt_h_.resize(Nc_);
    // SparseDownsample is torch.scatter_reduce(zeros, ..., reduce="mean") with the default include_self=True: the
    // zero it starts from counts too, so the "mean" divides by count + 1. The weights were trained with it.
    for (int j = 0; j < Nc_; ++j) inv_cnt_h_[j] = 1.0f / (count[j] + 1);
    nbr_f_h_ = hi3d::neighbor_table(coords);
    nbr_c_h_ = hi3d::neighbor_table(coarse);
    rope_tables(coarse, kHeadDim, cos_h_, sin_h_);

    // ---- graph ----
    const size_t meta = ggml_tensor_overhead() * 131072 + ggml_graph_overhead_custom(262144, false) + (1 << 20);
    ctx_ = ggml_init({ meta, nullptr, true });
    ggml_context* c = ctx_;
    auto input = [&](T* t) { ggml_set_input(t); return t; };
    x_ = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kLatent, N_));
    tf_ = input(ggml_new_tensor_1d(c, GGML_TYPE_F32, 256));
    cond_ = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kCond, Lc_));
    cos_ = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHeadDim / 2, 1, Nc_));
    sin_ = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHeadDim / 2, 1, Nc_));
    nbr_f_ = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)27 * N_));
    nbr_c_ = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)27 * Nc_));
    child_ = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)8 * Nc_));
    inv_cnt_ = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, Nc_));
    parent_ = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, N_));

    // timestep embedding (f32 weights), shared modulation, and the res blocks' embedding
    T* temb = lin(c, m, "t_embedder.mlp.2", ggml_silu(c, lin(c, m, "t_embedder.mlp.0", tf_)));   // [2112]
    T* mod = lin(c, m, "adaLN_modulation.1", ggml_silu(c, temb));                                // [6*2112]
    T* emb_act = ggml_silu(c, temb);

    auto downsample = [&](T* x) {                           // [C, N] -> [C, Nc], mean of the children
        T* zero = ggml_scale(c, ggml_view_2d(c, x, x->ne[0], 1, x->nb[1], 0), 0.0f);
        T* xz = ggml_concat(c, x, ggml_cont(c, zero), 1);
        T* acc = nullptr;
        for (int s = 0; s < 8; ++s) {
            T* idx = ggml_cont(c, ggml_view_1d(c, child_, Nc_, (size_t)s * Nc_ * ggml_element_size(child_)));
            T* g = ggml_get_rows(c, xz, idx);
            acc = acc ? ggml_add(c, acc, g) : g;
        }
        return ggml_mul(c, acc, inv_cnt_);
    };
    auto upsample = [&](T* x) { return ggml_get_rows(c, x, parent_); };   // [C, Nc] -> [C, N]

    // SparseResBlock3d: (resample) -> LN(affine) -> SiLU -> conv -> LN * (1 + scale) + shift -> SiLU -> conv -> SiLU
    // -> zero-init linear, + skip (linear when the width changes).
    auto resblock = [&](const std::string& pre, T* x, int mode /*0 keep, 1 down, 2 up*/) {
        T* e = lin(c, m, pre + ".emb_layers.1", emb_act);
        const int64_t hid = e->ne[0] / 2;
        T* scale = ggml_view_1d(c, e, hid, 0);
        T* shift = ggml_view_1d(c, e, hid, hid * ggml_element_size(e));
        if (mode == 1) x = downsample(x);
        if (mode == 2) x = upsample(x);
        const bool fine = mode != 1;                        // only the downsampling block runs on the coarse grid
        T* nbr = fine ? nbr_f_ : nbr_c_;
        const int n = fine ? N_ : Nc_;
        T* h = ggml_silu(c, layernorm(c, x, 1e-6f, m.get(pre + ".norm1.weight"), m.get(pre + ".norm1.bias")));
        h = trellis::sparse_submconv(c, m, pre + ".conv1.conv", h, nbr, n);
        h = ggml_norm(c, h, 1e-6f);
        h = ggml_add(c, ggml_add(c, h, ggml_mul(c, h, scale)), shift);
        h = trellis::sparse_submconv(c, m, pre + ".conv2.conv", ggml_silu(c, h), nbr, n);
        h = lin(c, m, pre + ".linear", ggml_silu(c, h));
        T* skip = m.has(pre + ".skip_connection.weight") ? lin(c, m, pre + ".skip_connection", x) : x;
        return ggml_add(c, h, skip);
    };

    T* h = lin(c, m, "input_layer", x_);                    // [256, N]
    T* skip0 = h = resblock("input_blocks.0", h, 0);        // [256, N]
    T* skip1 = h = resblock("input_blocks.1", h, 1);        // [2112, Nc]
    h = trellis::build_dit_torso(c, m, p_, h, mod, cond_, cos_, sin_);
    h = resblock("out_blocks.0", ggml_concat(c, h, skip1, 0), 2);   // [4224, Nc] -> [256, N]
    h = resblock("out_blocks.1", ggml_concat(c, h, skip0, 0), 0);   // [512, N] -> [256, N]
    out_ = lin(c, m, "out_layer", ggml_norm(c, h, 1e-5f));          // [32, N]
    ggml_set_output(out_);

    g_ = ggml_new_graph_custom(c, 262144, false);
    ggml_build_forward_expand(g_, out_);
    trellis::check_graph_supported(m.backend, g_, "hi3d-flow");
    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!ggml_gallocr_alloc_graph(alloc_, g_)) throw std::runtime_error("hi3d flow: graph allocation failed");
    alloc_bytes_ = ggml_gallocr_get_buffer_size(alloc_, 0);
}

Flow::~Flow() {
    if (alloc_) ggml_gallocr_free(alloc_);
    if (ctx_) ggml_free(ctx_);
}

std::vector<float> Flow::forward(const std::vector<float>& x, float t_scaled, const float* cond) {
    if ((int64_t)x.size() != (int64_t)kLatent * N_) throw std::runtime_error("hi3d flow: latent size");
    std::vector<float> tf(256);                             // TimestepEmbedder: [cos | sin], max period 10000
    for (int j = 0; j < 128; ++j) {
        const float f = std::exp(-std::log(10000.f) * j / 128.f);
        tf[j] = std::cos(t_scaled * f);
        tf[128 + j] = std::sin(t_scaled * f);
    }
    auto set = [](T* t, const void* d) { ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t)); };
    set(x_, x.data());
    set(tf_, tf.data());
    set(cond_, cond);
    set(cos_, cos_h_.data());
    set(sin_, sin_h_.data());
    set(nbr_f_, nbr_f_h_.data());
    set(nbr_c_, nbr_c_h_.data());
    set(child_, child_h_.data());
    set(inv_cnt_, inv_cnt_h_.data());
    set(parent_, parent_h_.data());
    if (ggml_backend_graph_compute(m_.backend, g_) != GGML_STATUS_SUCCESS) throw std::runtime_error("hi3d flow: compute");
    std::vector<float> out((size_t)kLatent * N_);
    ggml_backend_tensor_get(out_, out.data(), 0, out.size() * sizeof(float));
    return out;
}

} // namespace hi3d
