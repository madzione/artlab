// unimate-cli — one UniMate move for one skeleton (docs/rig-and-moves.md#any-shape). artlab writes the condition file (the skeleton in
// UniMate's joint order, normalised rest rows, graph arrays, token ids of the prompt and of every joint label, the
// starting noise); the engine embeds the texts with flan-t5, integrates the flow ODE with classifier-free guidance
// and writes the generated features, still normalised: f32 [frames][joints][12].
//
//   unimate-cli --models DIR [--model unimate_uniml3d_f60_v3.gguf] --input cond.bin --out features.f32 [--cpu]
//               [--dump-text texts.f32]
//
// Progress on stdout: "[unimate] ..." lines.
#include "unimate_net.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace unimate;

namespace {

struct Request {
    int J = 0, F = 0;
    float cfg = 3.0f;
    int solver = 0;   // 0 dopri5, 1 euler, 2 heun
    int steps = 50;
    float rtol = 1e-3f, atol = 1e-6f;
    Skeleton sk;
    std::vector<int32_t> label_text;            // [J] index into texts
    std::vector<std::vector<int32_t>> texts;    // texts[0] = the prompt
    std::vector<float> noise;                   // [F][J][12]
    int known_frames = 0;                       // frames pinned to `known` (motion expansion, docs/rig-and-moves.md#any-shape)
    std::vector<float> known;                   // [known_frames][J][12], normalised
};

struct Reader {
    std::ifstream f;
    explicit Reader(const std::string& p) : f(p, std::ios::binary) { if (!f) throw std::runtime_error("cannot open " + p); }
    template <class V> V get() { V v; f.read((char*)&v, sizeof v); if (!f) throw std::runtime_error("condition file too short"); return v; }
    template <class V> std::vector<V> vec(size_t n) {
        std::vector<V> v(n);
        f.read((char*)v.data(), (std::streamsize)(n * sizeof(V)));
        if (!f) throw std::runtime_error("condition file too short");
        return v;
    }
};

// Layout (little-endian), version 1: "UMC1", u32 J, u32 F, u32 n_texts, f32 cfg, u32 solver, u32 steps, f32 rtol,
// f32 atol, i32 parents[J], f32 tpos[J*12], i32 depth[J], i32 relation[J*J], i32 distance[J*J], f32 spectral[J*8],
// i32 label_text[J], then n_texts × (u32 n, i32 ids[n]), then f32 noise[F*J*12]; optionally u32 K and f32
// known[K*J*12]: the first K frames pinned to these (normalised) features, upstream's replacement sampling.
Request read_request(const std::string& path) {
    Reader r(path);
    char magic[4];
    r.f.read(magic, 4);
    if (!r.f || std::memcmp(magic, "UMC1", 4) != 0) throw std::runtime_error(path + " is not a UniMate condition file (UMC1)");
    Request q;
    q.J = (int)r.get<uint32_t>();
    q.F = (int)r.get<uint32_t>();
    const uint32_t n_texts = r.get<uint32_t>();
    q.cfg = r.get<float>();
    q.solver = (int)r.get<uint32_t>();
    q.steps = (int)r.get<uint32_t>();
    q.rtol = r.get<float>();
    q.atol = r.get<float>();
    if (q.J < 2 || q.J > 71 || q.F < 1 || q.F > 60) throw std::runtime_error("condition: J must be 2..71 and F 1..60");
    const size_t J = q.J;
    q.sk.J = q.J;
    q.sk.parents = r.vec<int32_t>(J);
    q.sk.tpos = r.vec<float>(J * 12);
    q.sk.depth = r.vec<int32_t>(J);
    q.sk.relation = r.vec<int32_t>(J * J);
    q.sk.distance = r.vec<int32_t>(J * J);
    q.sk.spectral = r.vec<float>(J * 8);
    q.label_text = r.vec<int32_t>(J);
    for (uint32_t i = 0; i < n_texts; ++i) q.texts.push_back(r.vec<int32_t>(r.get<uint32_t>()));
    q.noise = r.vec<float>((size_t)q.F * J * 12);
    if (r.f.peek() != std::char_traits<char>::eof()) {
        q.known_frames = (int)r.get<uint32_t>();
        if (q.known_frames < 0 || q.known_frames >= q.F) throw std::runtime_error("condition: pinned frames must be fewer than the frames");
        q.known = r.vec<float>((size_t)q.known_frames * J * 12);
    }
    for (int32_t t : q.label_text) if (t < 0 || t >= (int32_t)n_texts) throw std::runtime_error("condition: label text out of range");
    return q;
}

void axpy(std::vector<float>& y, float a, const std::vector<float>& x) { for (size_t i = 0; i < y.size(); ++i) y[i] += a * x[i]; }

double rms_norm(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += double(x) * x;
    return std::sqrt(s / std::max<size_t>(1, v.size()));
}

// Dormand–Prince 5(4) as torchdiffeq's dopri5 runs it (FSAL, RMS error norm, its initial step and step control),
// from t = 0 to 1; the last step is clipped to end at 1 (torchdiffeq would overshoot and interpolate).
std::vector<float> dopri5(Denoiser& d, std::vector<float> y, float rtol, float atol, int& accepted, int& rejected) {
    static const double C[7] = { 0, 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1, 1 };
    static const double A[7][6] = {
        {}, { 1.0 / 5 }, { 3.0 / 40, 9.0 / 40 }, { 44.0 / 45, -56.0 / 15, 32.0 / 9 },
        { 19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729 },
        { 9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656 },
        { 35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84 } };
    static const double B[7] = { 35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84, 0 };
    // The embedded 4th-order weights of torchdiffeq's _DORMAND_PRINCE_SHAMPINE_TABLEAU (its c_error = B − Bs).
    static const double Bs[7] = { 1951.0 / 21600, 0, 22642.0 / 50085, 451.0 / 720, -12231.0 / 42400, 649.0 / 6300, 1.0 / 60 };
    const size_t n = y.size();
    auto scaled = [&](const std::vector<float>& v, const std::vector<float>& ref) {
        std::vector<float> o(n);
        for (size_t i = 0; i < n; ++i) o[i] = v[i] / (atol + std::fabs(ref[i]) * rtol);
        return o;
    };
    double t = 0;
    std::vector<float> f0 = d.velocity(y, 0.0f);
    // torchdiffeq's _select_initial_step with order 4
    double h;
    {
        const double d0 = rms_norm(scaled(y, y)), d1 = rms_norm(scaled(f0, y));
        const double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
        std::vector<float> y1 = y;
        axpy(y1, (float)h0, f0);
        std::vector<float> f1 = d.velocity(y1, (float)h0), df(n);
        for (size_t i = 0; i < n; ++i) df[i] = f1[i] - f0[i];
        const double d2 = rms_norm(scaled(df, y)) / h0;
        const double h1 = (d1 <= 1e-15 && d2 <= 1e-15) ? std::max(1e-6, h0 * 1e-3) : std::pow(0.01 / std::max(d1, d2), 1.0 / 5);
        h = std::min(100 * h0, h1);
    }
    std::vector<std::vector<float>> k(7);
    while (t < 1.0 - 1e-12) {
        const double step = std::min(h, 1.0 - t);
        k[0] = f0;
        for (int s = 1; s < 7; ++s) {
            std::vector<float> ys = y;
            for (int j = 0; j < s; ++j) if (A[s][j] != 0) axpy(ys, (float)(step * A[s][j]), k[j]);
            k[s] = d.velocity(ys, (float)(t + C[s] * step));
        }
        std::vector<float> y5 = y, err(n, 0.0f);
        for (int s = 0; s < 7; ++s) {
            if (B[s] != 0) axpy(y5, (float)(step * B[s]), k[s]);
            axpy(err, (float)(step * (B[s] - Bs[s])), k[s]);
        }
        std::vector<float> tol(n);
        for (size_t i = 0; i < n; ++i) tol[i] = err[i] / (atol + rtol * std::max(std::fabs(y[i]), std::fabs(y5[i])));
        const double ratio = rms_norm(tol);
        const bool ok = ratio <= 1.0;
        if (ok) { t += step; y = y5; f0 = k[6]; ++accepted; } else { ++rejected; }
        // torchdiffeq's _optimal_step_size: safety 0.9, ifactor 10, dfactor 0.2 (1 after an accepted step), order 5
        double factor;
        if (ratio == 0) factor = 10.0;
        else factor = std::min(10.0, std::max(0.9 / std::pow(ratio, 1.0 / 5), ratio < 1 ? 1.0 : 0.2));
        h = step * factor;
        std::printf("[unimate] t %.4f/1 (%d evaluations)\n", t, d.evaluations);
        std::fflush(stdout);
        if (accepted + rejected > 2000) throw std::runtime_error("dopri5: more than 2000 steps");
    }
    return y;
}

// Fixed steps from t = 0 to 1. With pinned frames (`known`, the first `known.size()` values) this is upstream's
// replacement sampling (inbetween_sample_ode): after every step the pinned values are set to their interpolant
// (1 - t) * eps + t * known, eps being the starting noise, so at t = 1 they equal `known`.
std::vector<float> fixed_steps(Denoiser& d, std::vector<float> y, int steps, bool heun, const std::vector<float>& known = {}) {
    const std::vector<float> eps = y;
    auto pin = [&](float t) {
        for (size_t k = 0; k < known.size(); ++k) y[k] = (1.0f - t) * eps[k] + t * known[k];
    };
    pin(0.0f);
    for (int i = 0; i < steps; ++i) {
        const float t0 = (float)i / steps, t1 = (float)(i + 1) / steps, h = t1 - t0;
        std::vector<float> v = d.velocity(y, t0);
        if (!heun) {
            axpy(y, h, v);
        } else {
            std::vector<float> y1 = y;
            axpy(y1, h, v);
            std::vector<float> v1 = d.velocity(y1, t1);
            for (size_t j = 0; j < y.size(); ++j) y[j] += 0.5f * h * (v[j] + v1[j]);
        }
        pin(t1);
        std::printf("[unimate] step %d/%d\n", i + 1, steps);
        std::fflush(stdout);
    }
    return y;
}

} // namespace

int main(int argc, char** argv) {
    std::string models, model = "unimate_uniml3d_f60_v3.gguf", t5_file = "flan-t5-base-encoder.gguf", input, out, dump;
    bool cpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
        try {
            if (a == "--models") models = next();
            else if (a == "--model") model = next();
            else if (a == "--t5") t5_file = next();
            else if (a == "--input") input = next();
            else if (a == "--out") out = next();
            else if (a == "--dump-text") dump = next();
            else if (a == "--cpu") cpu = true;
            else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
        } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 2; }
    }
    if (models.empty() || input.empty() || (out.empty() && dump.empty())) {
        std::fprintf(stderr, "usage: unimate-cli --models DIR [--model FILE.gguf] --input cond.bin --out features.f32 [--cpu] [--dump-text texts.f32]\n");
        return 2;
    }
    try {
        const auto t_start = std::chrono::steady_clock::now();
        Request q = read_request(input);
        Backend be(cpu);
        std::printf("[unimate] backend %s, %d joints, %d frames, %zu texts\n", be.gpu ? "vulkan" : "cpu", q.J, q.F, q.texts.size());
        std::fflush(stdout);
        // Texts: each distinct one encoded once (labels repeat: three "Spine", "Left Middle Finger"…).
        std::vector<std::vector<float>> emb(q.texts.size());
        {
            Model t5(be, models + "/" + t5_file);
            std::map<std::vector<int32_t>, size_t> seen;
            for (size_t i = 0; i < q.texts.size(); ++i) {
                auto it = seen.find(q.texts[i]);
                if (it != seen.end()) { emb[i] = emb[it->second]; continue; }
                emb[i] = t5_encode(t5, q.texts[i]);
                seen[q.texts[i]] = i;
            }
            std::printf("[unimate] texts encoded (%zu distinct)\n", seen.size());
            std::fflush(stdout);
        }
        if (!dump.empty()) {
            std::ofstream f(dump, std::ios::binary);
            for (auto& e : emb) f.write((const char*)e.data(), (std::streamsize)(e.size() * sizeof(float)));
            if (out.empty()) return 0;
        }
        q.sk.names.resize((size_t)q.J * 768);
        for (int j = 0; j < q.J; ++j) std::copy(emb[q.label_text[j]].begin(), emb[q.label_text[j]].end(), q.sk.names.begin() + (size_t)j * 768);
        Model dn(be, models + "/" + model);
        std::printf("[unimate] denoiser %s, %.1f M parameters\n", dn.meta.count("general.name") ? dn.meta["general.name"].c_str() : model.c_str(), dn.n_params() / 1e6);
        std::fflush(stdout);
        Denoiser d(dn, be, q.sk, q.F, q.cfg, emb.empty() ? std::vector<float>(768, 0.0f) : emb[0]);
        int accepted = 0, rejected = 0;
        if (q.known_frames > 0 && q.solver == 0) {
            // Pinned frames need fixed steps (an adaptive solver's inner stages can't be re-pinned): upstream's 50 Euler.
            q.solver = 1;
            q.steps = 50;
        }
        if (q.known_frames > 0) std::printf("[unimate] %d frames pinned, %d %s steps\n", q.known_frames, q.steps, q.solver == 2 ? "Heun" : "Euler");
        std::vector<float> y = q.solver == 0 ? dopri5(d, q.noise, q.rtol, q.atol, accepted, rejected)
                                             : fixed_steps(d, q.noise, q.steps, q.solver == 2, q.known);
        debug_stats("features", y);
        std::ofstream f(out, std::ios::binary);
        f.write((const char*)y.data(), (std::streamsize)(y.size() * sizeof(float)));
        if (!f) throw std::runtime_error("cannot write " + out);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("[unimate] done: %d evaluations (%d steps accepted, %d rejected) %.1fs\n", d.evaluations, accepted, rejected, secs);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unimate-cli: %s\n", e.what());
        return 1;
    }
}
