// hi3d.cpp — Hi3D's image conditioning (see hi3d_cond.h).
#include "hi3d_cond.h"

#include "trellis_model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

namespace hi3d {
using T = ggml_tensor;
using trellis::Model;

// ------------------------------------------------------------------------------------------------ pixels

Rgb prepare_image(const uint8_t* rgba, int w, int h) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("prepare_image: empty image");
    int x0 = w, y0 = h, x1 = -1, y1 = -1;                   // PIL getbbox of the alpha channel: alpha > 0
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (rgba[((size_t)y * w + x) * 4 + 3]) { x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y); }
    int left = 0, upper = 0, side_w = w, side_h = h;
    if (x1 >= 0) {                                           // _crop_subject_square
        const int bw = x1 + 1 - x0, bh = y1 + 1 - y0, side = std::max(bw, bh);
        left = x0 - (side - bw) / 2;
        upper = y0 - (side - bh) / 2;
        side_w = side_h = side;
    }
    // white composite of the (possibly overhanging, transparent outside) crop, then the 1.2x white pad
    const int side = (int)(std::max(side_w, side_h) * 1.2);
    const int ox = (side - side_w) / 2, oy = (side - side_h) / 2;
    Rgb out;
    out.w = out.h = side;
    out.px.assign((size_t)side * side * 3, 255);
    for (int y = 0; y < side_h; ++y)
        for (int x = 0; x < side_w; ++x) {
            const int sx = left + x, sy = upper + y;
            if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
            const uint8_t* p = rgba + ((size_t)sy * w + sx) * 4;
            const int a = p[3];
            uint8_t* q = &out.px[((size_t)(oy + y) * side + ox + x) * 3];
            for (int ch = 0; ch < 3; ++ch)   // PIL paste with a mask: (src * a + dst * (255 - a)) / 255, rounded
                q[ch] = (uint8_t)((p[ch] * a + 255 * (255 - a) + 127) / 255);
        }
    return out;
}

static void normalise(std::vector<float>& chw, int S, const float mean[3], const float stdv[3]) {
    for (int ch = 0; ch < 3; ++ch)
        for (size_t i = 0; i < (size_t)S * S; ++i) {
            float& v = chw[(size_t)ch * S * S + i];
            v = (v - mean[ch]) / stdv[ch];
        }
}

std::vector<float> dino_pixels(const Rgb& img, int S) {
    std::vector<float> chw((size_t)3 * S * S);
    auto src = [](int o, int in, int out, int& i0, int& i1, float& l) {   // area_pixel_compute_source_index
        float r = (float)in / out * (o + 0.5f) - 0.5f;
        if (r < 0) r = 0;
        i0 = (int)r;
        i1 = std::min(i0 + 1, in - 1);
        l = r - i0;
    };
    for (int y = 0; y < S; ++y) {
        int y0, y1; float ly; src(y, img.h, S, y0, y1, ly);
        for (int x = 0; x < S; ++x) {
            int x0, x1; float lx; src(x, img.w, S, x0, x1, lx);
            for (int ch = 0; ch < 3; ++ch) {
                auto at = [&](int yy, int xx) { return img.px[((size_t)yy * img.w + xx) * 3 + ch] / 255.0f; };
                const float v = (1 - ly) * ((1 - lx) * at(y0, x0) + lx * at(y0, x1)) + ly * ((1 - lx) * at(y1, x0) + lx * at(y1, x1));
                chw[(size_t)ch * S * S + (size_t)y * S + x] = v;
            }
        }
    }
    const float mean[3] = { 0.485f, 0.456f, 0.406f }, stdv[3] = { 0.229f, 0.224f, 0.225f };
    normalise(chw, S, mean, stdv);
    return chw;
}

// PIL's resampling coefficients (precompute_coeffs) for the Lanczos filter (support 3).
static void pil_coeffs(int in, int out, std::vector<int>& bounds, std::vector<double>& k, int& ksize) {
    auto sinc = [](double x) { if (x == 0.0) return 1.0; x *= M_PI; return std::sin(x) / x; };
    auto lanczos = [&](double x) { return (x > -3.0 && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; };
    const double scale = (double)in / out, filterscale = std::max(scale, 1.0), support = 3.0 * filterscale;
    ksize = (int)std::ceil(support) * 2 + 1;
    bounds.assign((size_t)out * 2, 0);
    k.assign((size_t)out * ksize, 0.0);
    for (int xx = 0; xx < out; ++xx) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5); if (xmax > in) xmax = in;
        xmax -= xmin;
        double ww = 0;
        for (int x = 0; x < xmax; ++x) { const double w = lanczos((x + xmin - center + 0.5) * ss); k[(size_t)xx * ksize + x] = w; ww += w; }
        for (int x = 0; x < xmax; ++x) if (ww != 0.0) k[(size_t)xx * ksize + x] /= ww;
        bounds[(size_t)xx * 2] = xmin;
        bounds[(size_t)xx * 2 + 1] = xmax;
    }
}

static uint8_t clip8(double v) { return (uint8_t)std::clamp((int)std::floor(v + 0.5), 0, 255); }

std::vector<float> clip_pixels(const Rgb& img, int S) {
    // PIL: horizontal pass into an 8-bit image, then the vertical pass.
    std::vector<int> bx, by; std::vector<double> kx, ky; int kxs, kys;
    pil_coeffs(img.w, S, bx, kx, kxs);
    pil_coeffs(img.h, S, by, ky, kys);
    std::vector<uint8_t> tmp((size_t)img.h * S * 3);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < S; ++x)
            for (int ch = 0; ch < 3; ++ch) {
                double s = 0;
                for (int i = 0; i < bx[x * 2 + 1]; ++i) s += kx[(size_t)x * kxs + i] * img.px[((size_t)y * img.w + bx[x * 2] + i) * 3 + ch];
                tmp[((size_t)y * S + x) * 3 + ch] = clip8(s);
            }
    std::vector<float> chw((size_t)3 * S * S);
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x)
            for (int ch = 0; ch < 3; ++ch) {
                double s = 0;
                for (int i = 0; i < by[y * 2 + 1]; ++i) s += ky[(size_t)y * kys + i] * tmp[((size_t)(by[y * 2] + i) * S + x) * 3 + ch];
                chw[(size_t)ch * S * S + (size_t)y * S + x] = clip8(s) / 255.0f;
            }
    const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f }, stdv[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
    normalise(chw, S, mean, stdv);
    return chw;
}

// torch upsample_bicubic2d (align_corners=False, A = -0.75), [C, in, in] -> [C, out, out], channel-major input
// given token-major as [in*in][C].
static std::vector<float> bicubic_tokens(const float* tok, int C, int in, int out) {
    const double A = -0.75;
    auto c1 = [&](double x) { return ((A + 2) * x - (A + 3)) * x * x + 1; };
    auto c2 = [&](double x) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; };
    auto taps = [&](int o, int idx[4], double w[4]) {
        const double real = (double)in / out * (o + 0.5) - 0.5;
        const int i = (int)std::floor(real);
        const double t = real - i;
        w[0] = c2(t + 1); w[1] = c1(t); w[2] = c1(1 - t); w[3] = c2(2 - t);
        for (int k = 0; k < 4; ++k) idx[k] = std::clamp(i - 1 + k, 0, in - 1);
    };
    std::vector<float> res((size_t)out * out * C);
    for (int y = 0; y < out; ++y) {
        int iy[4]; double wy[4]; taps(y, iy, wy);
        for (int x = 0; x < out; ++x) {
            int ix[4]; double wx[4]; taps(x, ix, wx);
            float* dst = &res[((size_t)y * out + x) * C];
            for (int c = 0; c < C; ++c) {
                double s = 0;
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) s += wy[a] * wx[b] * tok[((size_t)iy[a] * in + ix[b]) * C + c];
                dst[c] = (float)s;
            }
        }
    }
    return res;
}

// ------------------------------------------------------------------------------------------------ graphs

static T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}
static T* ln(ggml_context* c, const Model& m, const std::string& p, T* x, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), m.get(p + ".weight")), m.get(p + ".bias"));
}
// Plain multi-head attention, q/k/v [1024, N] -> [1024, N], 16 heads of 64.
static T* mha(ggml_context* c, T* q, T* k, T* v) {
    const int64_t N = q->ne[1], HD = 64, NH = 16;
    auto heads = [&](T* t) { return ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, t, HD, NH, N), 0, 2, 1, 3)); };  // [HD,N,NH]
    T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, heads(k), heads(q)), nullptr, 1.0f / 8.0f, 0.0f);                  // [N,N,NH]
    T* v2 = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, HD, NH, N), 1, 2, 0, 3));                             // [N,HD,NH]
    T* o = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, v2, kq), 0, 2, 1, 3));                                       // [HD,NH,N]
    return ggml_reshape_2d(c, o, HD * NH, N);
}
// Patch embedding: conv S×S image with a 14×14 stride-14 kernel -> [1024, (S/14)^2], rows in h-major order.
static T* patches(ggml_context* c, T* w, T* img, int S) {
    T* pe = ggml_conv_2d(c, w, img, 14, 14, 0, 0, 1, 1);                  // [Wp, Hp, 1024, 1]
    pe = ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3));                    // [1024, Wp, Hp]
    return ggml_reshape_2d(c, pe, 1024, (int64_t)(S / 14) * (S / 14));
}

// Builds a graph with `build(ctx, inputs)`, uploads, computes on the model's backend and reads `out`.
static std::vector<float> run(const Model& m, const std::function<T*(ggml_context*, std::vector<std::pair<T*, const float*>>&)>& build) {
    const size_t meta = ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false) + (1 << 20);
    ggml_context* c = ggml_init({ meta, nullptr, true });
    std::vector<std::pair<T*, const float*>> inputs;
    T* out = build(c, inputs);
    ggml_set_output(out);
    ggml_cgraph* g = ggml_new_graph_custom(c, 16384, false);
    ggml_build_forward_expand(g, out);
    trellis::check_graph_supported(m.backend, g, "hi3d-cond");
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!ggml_gallocr_alloc_graph(alloc, g)) throw std::runtime_error("hi3d cond: graph allocation failed");
    for (auto& [t, d] : inputs) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
    if (ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("hi3d cond: compute failed");
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    ggml_gallocr_free(alloc);
    ggml_free(c);
    return res;
}

std::vector<float> dinov2_encode(const Model& m, const std::vector<float>& chw, int S) {
    if (S % 14) throw std::invalid_argument("dinov2: size must be a multiple of 14");
    const int G = S / 14, NP = G * G, N = NP + 1;
    // position embeddings: cls + the 37x37 grid resized to GxG (Dinov2Embeddings.interpolate_pos_encoding)
    const std::vector<float> pos0 = trellis::tensor_to_f32(m.get("embeddings.position_embeddings"));   // [1370 * 1024]
    const int G0 = (int)std::lround(std::sqrt((double)(pos0.size() / 1024 - 1)));
    std::vector<float> pos((size_t)N * 1024);
    std::copy(pos0.begin(), pos0.begin() + 1024, pos.begin());
    if (G0 == G) std::copy(pos0.begin() + 1024, pos0.end(), pos.begin() + 1024);
    else {
        const std::vector<float> grid = bicubic_tokens(pos0.data() + 1024, 1024, G0, G);
        std::copy(grid.begin(), grid.end(), pos.begin() + 1024);
    }
    return run(m, [&](ggml_context* c, std::vector<std::pair<T*, const float*>>& in) {
        T* img = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1); ggml_set_input(img); in.push_back({ img, chw.data() });
        T* gpos = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1024, N); ggml_set_input(gpos); in.push_back({ gpos, pos.data() });
        T* pe = ggml_add(c, patches(c, m.get("embeddings.patch_embeddings.projection.weight"), img, S),
                         m.get("embeddings.patch_embeddings.projection.bias"));
        T* x = ggml_concat(c, ggml_reshape_2d(c, m.get("embeddings.cls_token"), 1024, 1), pe, 1);
        x = ggml_add(c, x, gpos);
        for (int i = 0; i < 24; ++i) {
            const std::string b = "encoder.layer." + std::to_string(i);
            T* y = ln(c, m, b + ".norm1", x, 1e-6f);
            const std::string a = b + ".attention.attention";
            y = lin(c, m, b + ".attention.output.dense", mha(c, lin(c, m, a + ".query", y), lin(c, m, a + ".key", y), lin(c, m, a + ".value", y)));
            x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale1.lambda1")));
            y = ln(c, m, b + ".norm2", x, 1e-6f);
            y = lin(c, m, b + ".mlp.fc2", ggml_gelu_erf(c, lin(c, m, b + ".mlp.fc1", y)));
            x = ggml_add(c, x, ggml_mul(c, y, m.get(b + ".layer_scale2.lambda1")));
        }
        return ln(c, m, "layernorm", x, 1e-6f);
    });
}

std::vector<float> clip_encode(const Model& m, const std::vector<float>& chw) {
    const int S = 224, N = (S / 14) * (S / 14) + 1;
    return run(m, [&](ggml_context* c, std::vector<std::pair<T*, const float*>>& in) {
        T* img = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1); ggml_set_input(img); in.push_back({ img, chw.data() });
        const std::string e = "vision_model.embeddings";
        T* pe = patches(c, m.get(e + ".patch_embedding.weight"), img, S);   // no bias
        T* x = ggml_concat(c, ggml_reshape_2d(c, m.get(e + ".class_embedding"), 1024, 1), pe, 1);
        x = ggml_add(c, x, ggml_reshape_2d(c, m.get(e + ".position_embedding.weight"), 1024, N));
        x = ln(c, m, "vision_model.pre_layrnorm", x, 1e-5f);
        for (int i = 0; i < 24; ++i) {
            const std::string b = "vision_model.encoder.layers." + std::to_string(i);
            T* y = ln(c, m, b + ".layer_norm1", x, 1e-5f);
            const std::string a = b + ".self_attn";
            y = lin(c, m, a + ".out_proj", mha(c, lin(c, m, a + ".q_proj", y), lin(c, m, a + ".k_proj", y), lin(c, m, a + ".v_proj", y)));
            x = ggml_add(c, x, y);
            y = ln(c, m, b + ".layer_norm2", x, 1e-5f);
            y = lin(c, m, b + ".mlp.fc2", ggml_gelu_quick(c, lin(c, m, b + ".mlp.fc1", y)));
            x = ggml_add(c, x, y);
        }
        T* cls = ggml_view_2d(c, x, 1024, 1, x->nb[1], 0);
        return ln(c, m, "vision_model.post_layernorm", ggml_cont(c, cls), 1e-5f);
    });
}

std::vector<float> condition(const Model& dino, const Model& clip, const Rgb& prepared) {
    std::vector<float> d = dinov2_encode(dino, dino_pixels(prepared, 756), 756);
    std::vector<float> v = clip_encode(clip, clip_pixels(prepared, 224));
    const size_t ntok = d.size() / 1024;
    if (ntok != 2917 || v.size() != 1024) throw std::runtime_error("hi3d cond: unexpected encoder output size");
    auto l2 = [](float* p, int n) {                         // F.normalize, eps 1e-12
        double s = 0; for (int i = 0; i < n; ++i) s += (double)p[i] * p[i];
        const float inv = 1.0f / (float)std::max(std::sqrt(s), 1e-12);
        for (int i = 0; i < n; ++i) p[i] *= inv;
    };
    l2(v.data(), 1024);
    std::vector<float> out(ntok * 2048);
    for (size_t t = 0; t < ntok; ++t) {
        l2(&d[t * 1024], 1024);
        std::copy(d.begin() + t * 1024, d.begin() + (t + 1) * 1024, out.begin() + t * 2048);
        std::copy(v.begin(), v.end(), out.begin() + t * 2048 + 1024);
    }
    return out;
}

} // namespace hi3d
