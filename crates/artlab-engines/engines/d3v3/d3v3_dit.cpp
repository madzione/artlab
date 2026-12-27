// d3v3 engine: Direct3D-V3's denoiser (see d3v3_dit.h). Apache-2.0; ports DreamTechAI/Direct3D-V3 (MIT).
#include "d3v3_dit.h"

#include "trellis_model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>

namespace d3v3 {

namespace {

constexpr float kEps = 1e-6f;

int json_int(const std::string& j, const std::string& key, int fallback) {
    const size_t p = j.find("\"" + key + "\"");
    if (p == std::string::npos) return fallback;
    const size_t c = j.find(':', p);
    return c == std::string::npos ? fallback : (int)std::lround(std::atof(j.c_str() + c + 1));
}

// Columns [n0, n0 + n) of a persistent [rows, N] tensor (contiguous view).
T* cols(ggml_context* c, T* t, int64_t n0, int64_t n) {
    return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], n0 * t->nb[1]);
}
// Rows [r0, r0 + r) of a 2-D tensor, contiguous copy.
T* rows(ggml_context* c, T* t, int64_t r0, int64_t r) {
    return ggml_cont(c, ggml_view_2d(c, t, r, t->ne[1], t->nb[1], r0 * ggml_element_size(t)));
}
T* f32(ggml_context* c, T* t) { return t->type == GGML_TYPE_F32 ? ggml_cont(c, t) : ggml_cast(c, t, GGML_TYPE_F32); }

// Modulation with a per-channel vector: x * (1 + scale) + shift.
T* modulate(ggml_context* c, T* x, T* shift, T* scale) { return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift); }

} // namespace

DitConfig DitConfig::from(const Model& m) {
    DitConfig d;
    d.depth = 0;
    while (m.has("blocks." + std::to_string(d.depth) + ".norm1.weight")) ++d.depth;
    d.hidden = (int)m.get("blocks.0.norm1.weight")->ne[0];
    d.head_dim = (int)m.get("blocks.0.attn1.q_norm.weight")->ne[0];
    d.heads = d.hidden / d.head_dim;
    d.ctx_dim = (int)m.get("blocks.0.attn2.kv.weight")->ne[0];
    d.dec_ch = (int)m.get("decoder.input_proj.weight")->ne[1];
    while (m.has("decoder.res_blocks." + std::to_string(d.dec_blocks) + ".norm1.weight")) ++d.dec_blocks;
    d.window = json_int(m.config_json, "window_size", 64);
    d.shift = json_int(m.config_json, "shift_window", d.window / 2);
    d.patch = json_int(m.config_json, "patch_size", 8);
    d.time_factor = (float)json_int(m.config_json, "time_factor", 1000);
    return d;
}

int Denoiser::skip_slot(int layer) const {
    const int pushes = cfg_.depth / 2, pops = cfg_.depth - cfg_.depth / 2 - 1;
    const int first = pushes - pops;   // outputs of layers [first, pushes) are popped later
    return (layer >= first && layer < pushes) ? layer - first : -1;
}

Denoiser::Denoiser(const Model& m, const std::vector<std::array<int, 3>>& coords, int chunk, int host_skips_from)
    : m_(m), chunk_(chunk) {
    cfg_ = DitConfig::from(m);
    N_ = (int)coords.size();
    if (cfg_.heads % 2) throw std::runtime_error("d3v3: split-window attention needs an even head count");
    // Windows (calc_window_partition): partition 0 unshifted, 1 shifted; tokens sorted by window id.
    for (int p = 0; p < 2; ++p) {
        const int sh = p ? cfg_.shift : 0, ws = cfg_.window;
        int mx[3] = { 0, 0, 0 };
        for (auto& c : coords) for (int a = 0; a < 3; ++a) mx[a] = std::max(mx[a], c[a] + sh);
        int nw[3];
        for (int a = 0; a < 3; ++a) nw[a] = (mx[a] + 1 + ws - 1) / ws;
        std::vector<int64_t> id(N_);
        for (int i = 0; i < N_; ++i) {
            const auto& c = coords[i];
            id[i] = ((int64_t)((c[0] + sh) / ws) * nw[1] + (c[1] + sh) / ws) * nw[2] + (c[2] + sh) / ws;
        }
        fwd_[p].resize(N_);
        std::iota(fwd_[p].begin(), fwd_[p].end(), 0);
        std::stable_sort(fwd_[p].begin(), fwd_[p].end(), [&](int a, int b) { return id[a] < id[b]; });
        for (int j = 0; j < N_;) {
            int e = j;
            while (e < N_ && id[fwd_[p][e]] == id[fwd_[p][j]]) ++e;
            ranges_[p].push_back({ j, e });
            j = e;
        }
    }
    // RoPE phases (SparseRotaryPositionEmbedder): pair j = axis·F + f, angle coord[axis] / 10000^(f / F), F = D/2/3.
    const int half = cfg_.head_dim / 2, F = half / 3;
    rcos_.assign((size_t)half * N_, 1.0f);
    rsin_.assign((size_t)half * N_, 0.0f);
    for (int i = 0; i < N_; ++i)
        for (int a = 0; a < 3; ++a)
            for (int f = 0; f < F; ++f) {
                const double ang = coords[i][a] / std::pow(10000.0, (double)f / F);
                rcos_[(size_t)i * half + a * F + f] = (float)std::cos(ang);
                rsin_[(size_t)i * half + a * F + f] = (float)std::sin(ang);
            }
    const int H = cfg_.hidden, P3 = cfg_.patch * cfg_.patch * cfg_.patch;
    X_ = p_.make(GGML_TYPE_F32, H, N_);
    XN_ = p_.make(GGML_TYPE_F32, P3, N_);
    QKV_ = p_.make(GGML_TYPE_F16, 3 * H, N_);
    O_ = p_.make(GGML_TYPE_F16, H, N_);
    D_ = p_.make(GGML_TYPE_F32, (int64_t)cfg_.dec_ch * P3, N_);
    cos_ = p_.make(GGML_TYPE_F32, half, N_);
    sin_ = p_.make(GGML_TYPE_F32, half, N_);
    for (int p = 0; p < 2; ++p) fwdT_[p] = p_.make(GGML_TYPE_I32, N_);
    // The U-Net skips (depth/2 − 1 of them, 3 KB per token each) stay on the card for small token counts; above
    // `host_skips_from` they go to RAM through one device slot (a ~0.5 GB copy each way at 180k tokens).
    int slots = 0;
    for (int l = 0; l < cfg_.depth; ++l) slots += skip_slot(l) >= 0;
    host_skips_ = N_ > host_skips_from;
    for (int s = 0; s < (host_skips_ ? 1 : slots); ++s) skips_.push_back(p_.make(GGML_TYPE_F16, H, N_));
    if (host_skips_) host_.assign(slots, std::vector<uint16_t>((size_t)H * N_));
    p_.alloc(m);
    ggml_backend_tensor_set(cos_, rcos_.data(), 0, ggml_nbytes(cos_));
    ggml_backend_tensor_set(sin_, rsin_.data(), 0, ggml_nbytes(sin_));
    for (int p = 0; p < 2; ++p) {
        ggml_backend_tensor_set(fwdT_[p], fwd_[p].data(), 0, ggml_nbytes(fwdT_[p]));
    }
    exec_ = std::make_unique<Exec>(m);
    size_t w0 = 0, w1 = 0;
    for (auto& r : ranges_[0]) w0 = std::max<size_t>(w0, r[1] - r[0]);
    for (auto& r : ranges_[1]) w1 = std::max<size_t>(w1, r[1] - r[0]);
    printf("      [d3v3] %d tokens, depth %d, windows %zu + %zu (largest %zu / %zu tokens), persistent %.0f MB, skips %s\n",
           N_, cfg_.depth, ranges_[0].size(), ranges_[1].size(), w0, w1, p_.bytes() / 1048576.0,
           host_skips_ ? "in RAM" : "on the card");
}

Denoiser::~Denoiser() = default;
size_t Denoiser::persistent_bytes() const { return p_.bytes(); }
size_t Denoiser::graph_peak() const { return exec_ ? exec_->peak() : 0; }

void Denoiser::store_qkv(ggml_context* c, Io& io, T* qkv, const std::string& attn, int64_t n0, int64_t n) {
    const int H = cfg_.hidden, D = cfg_.head_dim, NH = cfg_.heads, half = D / 2;
    T* cs = ggml_cont(c, ggml_view_4d(c, cos_, 1, half, 1, n, sizeof(float), cos_->nb[1], cos_->nb[1], n0 * cos_->nb[1]));
    T* sn = ggml_cont(c, ggml_view_4d(c, sin_, 1, half, 1, n, sizeof(float), sin_->nb[1], sin_->nb[1], n0 * sin_->nb[1]));
    auto rope_norm = [&](T* x, const std::string& norm) {   // x [D·NH, n]: interleaved-pair RoPE, then RMSNorm·w
        T* r = ggml_reshape_4d(c, ggml_cont(c, x), 2, half, NH, n);
        T* xe = ggml_cont(c, ggml_view_4d(c, r, 1, half, NH, n, r->nb[1], r->nb[2], r->nb[3], 0));
        T* xo = ggml_cont(c, ggml_view_4d(c, r, 1, half, NH, n, r->nb[1], r->nb[2], r->nb[3], ggml_element_size(r)));
        T* re = ggml_sub(c, ggml_mul(c, xe, cs), ggml_mul(c, xo, sn));
        T* ro = ggml_add(c, ggml_mul(c, xe, sn), ggml_mul(c, xo, cs));
        T* y = ggml_reshape_3d(c, ggml_concat(c, re, ro, 0), D, NH, n);
        y = ggml_mul(c, ggml_rms_norm(c, y, kEps), m_.get(attn + "." + norm + ".weight"));
        return ggml_reshape_2d(c, y, (int64_t)D * NH, n);
    };
    T* q = rope_norm(rows(c, qkv, 0, H), "q_norm");
    T* k = rope_norm(rows(c, qkv, H, H), "k_norm");
    T* v = rows(c, qkv, 2 * H, H);
    T* all = ggml_concat(c, ggml_concat(c, q, k, 0), v, 0);   // [3H, n]
    io.nodes.push_back(ggml_cpy(c, all, cols(c, QKV_, n0, n)));
}

void Denoiser::window_attention(const char* tag) {
    // Each window's q/k/v rows are gathered from QKV_ and its output is scattered straight back into O_ (set_rows):
    // no sorted copy, no concatenation, so the graph holds only one window's tensors at a time.
    exec_->run(tag, [&](ggml_context* c, Io& io) {
        const int H = cfg_.hidden, D = cfg_.head_dim, hh = cfg_.heads / 2, Hh = hh * D;
        for (int p = 0; p < 2; ++p) {
            auto half = [&](T* t, int64_t r0) {   // rows [r0, r0 + Hh) of every column, a row-contiguous view
                return ggml_view_2d(c, t, Hh, N_, t->nb[1], r0 * ggml_element_size(t));
            };
            T* dst = half(O_, (int64_t)p * Hh);
            for (auto& r : ranges_[p]) {
                const int64_t len = r[1] - r[0];
                T* idx = ggml_view_1d(c, fwdT_[p], len, (size_t)r[0] * sizeof(int32_t));
                auto part = [&](int64_t r0) { return ggml_reshape_3d(c, ggml_get_rows(c, half(QKV_, r0), idx), D, hh, len); };
                T* a = attention(c, part((int64_t)p * Hh), part(H + (int64_t)p * Hh), part(2 * H + (int64_t)p * Hh));
                io.nodes.push_back(ggml_set_rows(c, dst, a, idx));
            }
        }
    });
}

void Denoiser::set_context(const std::vector<float>& ctx, int M) {
    if ((int64_t)ctx.size() != (int64_t)cfg_.ctx_dim * M) throw std::runtime_error("d3v3: picture features size");
    ctxp_ = std::make_unique<Persist>();
    ctx_ = ctxp_->make(GGML_TYPE_F32, cfg_.ctx_dim, M);
    ctxp_->alloc(m_);
    ggml_backend_tensor_set(ctx_, ctx.data(), 0, ggml_nbytes(ctx_));
    M_ = M;
}

std::vector<float> Denoiser::forward(const std::vector<float>& x, float t, bool cond) {
    if (cond && !ctx_) throw std::logic_error("d3v3: forward with the picture before set_context");
    const bool ctx = cond;
    const int H = cfg_.hidden, P3 = cfg_.patch * cfg_.patch * cfg_.patch, C = cfg_.dec_ch;
    if ((int64_t)x.size() != (int64_t)P3 * N_) throw std::runtime_error("d3v3: latent size");
    ggml_backend_tensor_set(XN_, x.data(), 0, ggml_nbytes(XN_));
    const std::vector<float> tf = timestep_embedding(t * cfg_.time_factor, H);
    // t embedding and every block's adaLN modulation (shift, scale, gate for attention; shift, scale, gate for the MLP)
    auto mods = exec_->run("d3v3-mod", [&](ggml_context* c, Io& io) {
        T* temb = lin(c, m_, "t_embedder.mlp.2", gelu(c, lin(c, m_, "t_embedder.mlp.0", io.f32(c, tf.data(), H))));
        T* s = ggml_silu(c, temb);
        for (int l = 0; l < cfg_.depth; ++l) io.read.push_back(lin(c, m_, "blocks." + std::to_string(l) + ".adaLN_modulation.1", s));
    });
    // embed
    exec_->run("d3v3-embed", [&](ggml_context* c, Io& io) {
        for (int64_t n0 = 0; n0 < N_; n0 += chunk_) {
            const int64_t n = std::min<int64_t>(chunk_, N_ - n0);
            io.nodes.push_back(ggml_cpy(c, lin(c, m_, "x_embedder", ggml_cont(c, cols(c, XN_, n0, n))), cols(c, X_, n0, n)));
        }
    });
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string b = "blocks." + std::to_string(l);
        const std::vector<float>& mod = mods[l];   // [6H]
        const bool merge = l > cfg_.depth / 2;
        // pushes after layers [0, depth/2), pops from layer depth/2 + 1 on: layer l takes layer 2·(depth/2) − l's output
        const int popped = merge ? skip_slot(2 * (cfg_.depth / 2) - l) : -1;
        if (merge && host_skips_) ggml_backend_tensor_set(skips_[0], host_[popped].data(), 0, ggml_nbytes(skips_[0]));
        // A
        exec_->run("d3v3-A", [&](ggml_context* c, Io& io) {
            T* shift = io.f32(c, mod.data(), H);
            T* scale = io.f32(c, mod.data() + H, H);
            for (int64_t n0 = 0; n0 < N_; n0 += chunk_) {
                const int64_t n = std::min<int64_t>(chunk_, N_ - n0);
                T* xc = ggml_cont(c, cols(c, X_, n0, n));
                if (merge) {
                    if (popped < 0) throw std::logic_error("d3v3: no skip for layer " + std::to_string(l));
                    T* sk = f32(c, cols(c, skips_[host_skips_ ? 0 : popped], n0, n));
                    xc = lin(c, m_, b + ".skip_linear", ggml_concat(c, sk, xc, 0));
                    xc = layernorm(c, xc, kEps, m_.get(b + ".skip_norm.weight"), m_.get(b + ".skip_norm.bias"));
                    io.nodes.push_back(ggml_cpy(c, xc, cols(c, X_, n0, n)));
                }
                T* h = modulate(c, layernorm(c, xc, kEps, m_.get(b + ".norm1.weight"), m_.get(b + ".norm1.bias")), shift, scale);
                store_qkv(c, io, ggml_mul_mat(c, m_.get(b + ".attn1.qkv.weight"), h), b + ".attn1", n0, n);
            }
        });
        // B
        window_attention("d3v3-B");
        // C
        exec_->run("d3v3-C", [&](ggml_context* c, Io& io) {
            T* gate = io.f32(c, mod.data() + 2 * H, H);
            T* shift2 = io.f32(c, mod.data() + 3 * H, H);
            T* scale2 = io.f32(c, mod.data() + 4 * H, H);
            T* gate2 = io.f32(c, mod.data() + 5 * H, H);
            T *kc = nullptr, *vc = nullptr;
            if (ctx) {
                T* kv = ggml_mul_mat(c, m_.get(b + ".attn2.kv.weight"), ctx_);   // [2H, M]
                kc = head_norm(c, rows(c, kv, 0, H), cfg_.head_dim, cfg_.heads, kEps, m_.get(b + ".attn2.k_norm.weight"), nullptr);
                vc = ggml_reshape_3d(c, rows(c, kv, H, H), cfg_.head_dim, cfg_.heads, M_);
            }
            const int slot = skip_slot(l);
            for (int64_t n0 = 0; n0 < N_; n0 += chunk_) {
                const int64_t n = std::min<int64_t>(chunk_, N_ - n0);
                T* xc = ggml_cont(c, cols(c, X_, n0, n));
                xc = ggml_add(c, xc, ggml_mul(c, lin(c, m_, b + ".attn1.out_proj", f32(c, cols(c, O_, n0, n))), gate));
                T* h = layernorm(c, xc, kEps, m_.get(b + ".norm2.weight"), m_.get(b + ".norm2.bias"));
                T* cross;
                if (ctx) {
                    T* q = head_norm(c, lin(c, m_, b + ".attn2.to_q", h), cfg_.head_dim, cfg_.heads, kEps, m_.get(b + ".attn2.q_norm.weight"), nullptr);
                    cross = lin(c, m_, b + ".attn2.out_proj", attention(c, q, kc, vc));
                } else {   // all-zero picture features: k = v = 0, the output is out_proj's bias
                    cross = ggml_repeat(c, m_.get(b + ".attn2.out_proj.bias"), xc);
                }
                xc = ggml_add(c, xc, cross);
                h = modulate(c, layernorm(c, xc, kEps, m_.get(b + ".norm3.weight"), m_.get(b + ".norm3.bias")), shift2, scale2);
                xc = ggml_add(c, xc, ggml_mul(c, lin(c, m_, b + ".mlp.fc2", gelu(c, lin(c, m_, b + ".mlp.fc1", h))), gate2));
                io.nodes.push_back(ggml_cpy(c, xc, cols(c, X_, n0, n)));
                if (slot >= 0) io.nodes.push_back(ggml_cpy(c, xc, cols(c, skips_[host_skips_ ? 0 : slot], n0, n)));
            }
        });
        if (skip_slot(l) >= 0 && host_skips_) ggml_backend_tensor_get(skips_[0], host_[skip_slot(l)].data(), 0, ggml_nbytes(skips_[0]));
    }
    // ---- PixelAttentionDecoder: per-voxel state D [C·512, N] (voxel-major, channel-minor) ----
    const int dchunk = std::max(1, chunk_ / 2);
    exec_->run("d3v3-dec-in", [&](ggml_context* c, Io& io) {
        for (int64_t n0 = 0; n0 < N_; n0 += dchunk) {
            const int64_t n = std::min<int64_t>(dchunk, N_ - n0);
            T* xn = ggml_reshape_3d(c, ggml_cont(c, cols(c, XN_, n0, n)), 1, P3, n);   // patches in the batch dim:
            T* d = lin(c, m_, "decoder.input_proj", xn);   // [C, 512, n]; a [1, 512·n] matmul has too many workgroups
            io.nodes.push_back(ggml_cpy(c, ggml_reshape_2d(c, d, (int64_t)C * P3, n), cols(c, D_, n0, n)));
        }
    });
    auto modk = [&](ggml_context* c, T* mod, int k, int64_t n) {   // mod [6·C·512, n] -> [C, 512, n] of slot k
        T* m4 = ggml_reshape_4d(c, mod, C, 6, P3, n);
        return ggml_cont(c, ggml_view_3d(c, m4, C, P3, n, m4->nb[2], m4->nb[3], k * m4->nb[1]));
    };
    for (int j = 0; j < cfg_.dec_blocks; ++j) {
        const std::string b = "decoder.res_blocks." + std::to_string(j);
        exec_->run("d3v3-dec-A", [&](ggml_context* c, Io& io) {
            for (int64_t n0 = 0; n0 < N_; n0 += dchunk) {
                const int64_t n = std::min<int64_t>(dchunk, N_ - n0);
                T* mod = lin(c, m_, b + ".adaLN_modulation.1", ggml_silu(c, ggml_cont(c, cols(c, X_, n0, n))));
                T* d = ggml_reshape_3d(c, ggml_cont(c, cols(c, D_, n0, n)), C, P3, n);
                T* h = layernorm(c, d, kEps, m_.get(b + ".norm1.weight"), m_.get(b + ".norm1.bias"));
                h = ggml_add(c, ggml_add(c, h, ggml_mul(c, h, modk(c, mod, 1, n))), modk(c, mod, 0, n));
                T* compact = lin(c, m_, b + ".compact_proj", ggml_reshape_2d(c, h, (int64_t)C * P3, n));   // [H, n]
                store_qkv(c, io, ggml_mul_mat(c, m_.get(b + ".attn1.qkv.weight"), compact), b + ".attn1", n0, n);
            }
        });
        window_attention("d3v3-dec-B");
        exec_->run("d3v3-dec-C", [&](ggml_context* c, Io& io) {
            for (int64_t n0 = 0; n0 < N_; n0 += dchunk) {
                const int64_t n = std::min<int64_t>(dchunk, N_ - n0);
                T* mod = lin(c, m_, b + ".adaLN_modulation.1", ggml_silu(c, ggml_cont(c, cols(c, X_, n0, n))));
                T* d = ggml_reshape_3d(c, ggml_cont(c, cols(c, D_, n0, n)), C, P3, n);
                T* att = lin(c, m_, b + ".compact_unproj", lin(c, m_, b + ".attn1.out_proj", f32(c, cols(c, O_, n0, n))));
                T* r = ggml_add(c, d, ggml_mul(c, ggml_reshape_3d(c, att, C, P3, n), modk(c, mod, 2, n)));
                T* h = layernorm(c, r, kEps, m_.get(b + ".norm2.weight"), m_.get(b + ".norm2.bias"));
                h = ggml_add(c, ggml_add(c, h, ggml_mul(c, h, modk(c, mod, 4, n))), modk(c, mod, 3, n));
                T* mlp = lin(c, m_, b + ".mlp.fc2", gelu(c, lin(c, m_, b + ".mlp.fc1", h)));
                d = ggml_add(c, r, ggml_mul(c, mlp, modk(c, mod, 5, n)));
                io.nodes.push_back(ggml_cpy(c, ggml_reshape_2d(c, d, (int64_t)C * P3, n), cols(c, D_, n0, n)));
            }
        });
    }
    std::vector<float> out;
    out.reserve((size_t)P3 * N_);
    auto res = exec_->run("d3v3-dec-out", [&](ggml_context* c, Io& io) {
        for (int64_t n0 = 0; n0 < N_; n0 += dchunk) {
            const int64_t n = std::min<int64_t>(dchunk, N_ - n0);
            T* d = ggml_reshape_3d(c, ggml_cont(c, cols(c, D_, n0, n)), C, P3, n);
            io.read.push_back(ggml_clamp(c, lin(c, m_, "decoder.final_layer.linear", ggml_norm(c, d, kEps)), -1.0f, 1.0f));
        }
    });
    for (auto& r : res) out.insert(out.end(), r.begin(), r.end());
    return out;
}

} // namespace d3v3
