// d3v3 engine: picture preparation (see d3v3_image.h). Apache-2.0.
#include "d3v3_image.h"

#include <algorithm>
#include <cmath>

namespace d3v3 {

namespace {

struct Coeffs {
    std::vector<int> start, size;
    std::vector<double> w;
    int k = 0;
};

double kernel(Filter f, double x) {
    x = std::abs(x);
    if (f == Filter::triangle) return x < 1.0 ? 1.0 - x : 0.0;
    const double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// PIL's / torch's antialiased coefficients: the filter is widened by the downscale factor.
Coeffs coeffs(int in, int out, Filter f) {
    Coeffs c;
    const double half = f == Filter::triangle ? 1.0 : 2.0;
    const double scale = (double)in / out, fs = std::max(scale, 1.0), support = half * fs, ss = 1.0 / fs;
    c.k = (int)std::ceil(support) * 2 + 1;
    c.start.resize(out);
    c.size.resize(out);
    c.w.assign((size_t)out * c.k, 0.0);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = (int)(center + support + 0.5);
        if (hi > in) hi = in;
        double sum = 0;
        for (int x = lo; x < hi; ++x) {
            const double w = kernel(f, (x - center + 0.5) * ss);
            c.w[(size_t)o * c.k + (x - lo)] = w;
            sum += w;
        }
        if (sum != 0)
            for (int x = lo; x < hi; ++x) c.w[(size_t)o * c.k + (x - lo)] /= sum;
        c.start[o] = lo;
        c.size[o] = hi - lo;
    }
    return c;
}

} // namespace

std::vector<double> resample(const std::vector<double>& src, int w, int h, int C, int ow, int oh, Filter f, bool round8) {
    const Coeffs cx = coeffs(w, ow, f), cy = coeffs(h, oh, f);
    auto fix = [&](double v) { return round8 ? std::clamp(std::floor(v + 0.5), 0.0, 255.0) : v; };
    std::vector<double> tmp((size_t)h * ow * C);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < ow; ++x)
            for (int ch = 0; ch < C; ++ch) {
                double s = 0;
                for (int i = 0; i < cx.size[x]; ++i) s += cx.w[(size_t)x * cx.k + i] * src[((size_t)y * w + cx.start[x] + i) * C + ch];
                tmp[((size_t)y * ow + x) * C + ch] = fix(s);
            }
    std::vector<double> out((size_t)oh * ow * C);
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
            for (int ch = 0; ch < C; ++ch) {
                double s = 0;
                for (int i = 0; i < cy.size[y]; ++i) s += cy.w[(size_t)y * cy.k + i] * tmp[((size_t)(cy.start[y] + i) * ow + x) * C + ch];
                out[((size_t)y * ow + x) * C + ch] = fix(s);
            }
    return out;
}

std::vector<float> d3v3_pixels(const uint8_t* rgba, int w, int h, int S) {
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    size_t count = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (rgba[((size_t)y * w + x) * 4 + 3]) {
                ++count;
                x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
            }
    if (count < 0.001 * (double)w * h) { x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1; }
    const int cw = x1 + 1 - x0, ch = y1 + 1 - y0, side = std::max(cw, ch);
    const int ox = (side - cw) / 2, oy = (side - ch) / 2;
    std::vector<double> sq((size_t)side * side * 3, 255.0);   // white padding
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint8_t* p = rgba + ((size_t)(y0 + y) * w + x0 + x) * 4;
            const double a = p[3] / 255.0;
            for (int c = 0; c < 3; ++c)   // grey 127 behind, truncated to uint8, stored as BGR
                sq[((size_t)(oy + y) * side + ox + x) * 3 + (2 - c)] = std::floor(127.0 * (1.0 - a) + p[c] * a);
        }
    std::vector<double> img = resample(sq, side, side, 3, 1536, 1536, Filter::triangle, true);
    for (double& v : img) v /= 255.0;
    if (S != 1536) img = resample(img, 1536, 1536, 3, S, S, Filter::cubic, false);
    const double mean[3] = { 0.485, 0.456, 0.406 }, stdv[3] = { 0.229, 0.224, 0.225 };
    std::vector<float> chw((size_t)3 * S * S);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < S * S; ++i) chw[(size_t)c * S * S + i] = (float)((img[(size_t)i * 3 + c] - mean[c]) / stdv[c]);
    return chw;
}

} // namespace d3v3
