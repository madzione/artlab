// lato2-cli — LATO.2 mesh generation for artlab (docs/game-ready.md#triangles-with-lato2). artlab prepares the input (the mesh's active 64³ voxels and
// the 518² conditioning render, artlab_geo::lato) and builds the faces from the edges this writes.
//
// input  (--input): "LT2I", u32 version 1, u32 n_active, u32 image size (518), i32 active[n][3], u8 rgb[518²·3]
// output (--out):   "LT2O", u32 version 1, u32 n_vertices, u32 n_edges, i32 cells[n][3] (1024³), f32 offsets[n][3]
//                   (half-cells), u32 edges[m][2] (u < v)
// Progress lines on stdout start with "[lato2] ".
#include "lato2_net.h"
#include "trellis_model.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

using namespace lato2;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int usage(const char* argv0) {
    fprintf(stderr,
            "usage: %s --models DIR --input IN.bin --out OUT.bin [--vertices 2000] [--seed 42] [--vflow-steps 24] "
            "[--tflow-steps 50] [--cfg 3] [--threshold 0.5] [--edge-threshold 0] [--gpu 0]\n"
            "  DIR holds lato2.gguf and dinov2-reg-large.gguf (made by `artlab install lato2`).\n",
            argv0);
    return 2;
}

template <class V> static void read_into(std::ifstream& f, V* p, size_t n) {
    f.read(reinterpret_cast<char*>(p), n * sizeof(V));
    if (!f) throw std::runtime_error("input ends early");
}

int main(int argc, char** argv) {
    std::string models, input, out;
    int vertices = 2000, vsteps = 24, tsteps = 50, gpu = 0;
    unsigned seed = 42;
    float cfg = 3.0f, threshold = 0.5f, edge_threshold = 0.0f;
    try {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--models") models = next();
        else if (a == "--input") input = next();
        else if (a == "--out") out = next();
        else if (a == "--vertices") vertices = std::stoi(next());
        else if (a == "--seed") seed = (unsigned)std::stoul(next());
        else if (a == "--vflow-steps") vsteps = std::stoi(next());
        else if (a == "--tflow-steps") tsteps = std::stoi(next());
        else if (a == "--cfg") cfg = std::stof(next());
        else if (a == "--threshold") threshold = std::stof(next());
        else if (a == "--edge-threshold") edge_threshold = std::stof(next());
        else if (a == "--gpu") gpu = std::stoi(next());
        else return usage(argv[0]);
    }
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    if (models.empty() || input.empty() || out.empty()) return usage(argv[0]);
    if (vertices < 200 || vertices > kMaxVertices || vsteps < 1 || tsteps < 1) {
        fprintf(stderr, "--vertices must be 200..10000, the step counts at least 1\n");
        return 2;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const double t0 = now();
        std::ifstream f(input, std::ios::binary);
        if (!f) throw std::runtime_error("can't open " + input);
        char magic[4];
        uint32_t head[3];
        read_into(f, magic, 4);
        read_into(f, head, 3);
        if (memcmp(magic, "LT2I", 4) || head[0] != 1) throw std::runtime_error(input + " is not a lato2 input (version 1)");
        if (head[2] != (uint32_t)kDinoSize) throw std::runtime_error("the conditioning image must be 518²");
        std::vector<Coord> active(head[1]);
        for (auto& q : active) read_into(f, q.data(), 3);
        std::vector<uint8_t> rgb((size_t)kDinoSize * kDinoSize * 3);
        read_into(f, rgb.data(), rgb.size());
        if (active.empty()) throw std::runtime_error("no active voxels");

        trellis::Model dino = trellis::Model::load(models + "/dinov2-reg-large.gguf", gpu);
        std::vector<float> cond = dino_encode(dino, rgb.data());
        if (const char* p = getenv("LATO2_DINO_OUT")) {   // debug: write the image tokens and stop
            std::ofstream df(p, std::ios::binary);
            df.write(reinterpret_cast<const char*>(cond.data()), cond.size() * 4);
            return 0;
        }
        debug_stats("dino tokens", cond);
        dino.free();
        trellis::Model m = trellis::Model::load(models + "/lato2.gguf", gpu);
        printf("[lato2] conditioning %.1fs, %zu active voxels\n", now() - t0, active.size());

        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int64_t N = active.size();
        std::vector<float> x(N * kLatent);
        for (auto& v : x) v = nd(rng);
        if (!getenv("LATO2_LATENT_IN")) {
            // VertFlowEulerCfgSampler: t from 1 to 0, v = (1 + cfg)·v(cond) − cfg·v(zeros).
            VFlow vf(m, active);
            const std::vector<float> zeros(cond.size(), 0.0f);
            for (int s = 0; s < vsteps; ++s) {
                const float t = 1.0f - (float)s / vsteps, tp = 1.0f - (float)(s + 1) / vsteps;
                const std::vector<float> vc = vf.forward(x, t, (float)vertices, cond);
                const std::vector<float> vu = vf.forward(x, t, (float)vertices, zeros);
                if (s == 0 && getenv("LATO2_DEBUG")) {
                    double xv = 0, xx = 0, vv = 0, cu = 0;
                    for (size_t i = 0; i < x.size(); ++i) { xv += x[i] * vc[i]; xx += x[i] * x[i]; vv += vc[i] * vc[i]; cu += (double)(vc[i] - vu[i]) * (vc[i] - vu[i]); }
                    printf("[lato2] debug v-flow t=1: corr(v, noise) %.3f, rms v %.3f, rms(v_cond - v_uncond) %.3f\n", xv / std::sqrt(xx * vv), std::sqrt(vv / x.size()), std::sqrt(cu / x.size()));
                }
                for (size_t i = 0; i < x.size(); ++i) x[i] -= (t - tp) * ((1.0f + cfg) * vc[i] - cfg * vu[i]);
                printf("[lato2] vertex flow %d/%d\n", s + 1, vsteps);
            }
        }
        debug_stats("v-flow latent", x);
        if (const char* p = getenv("LATO2_LATENT_OUT")) { std::ofstream lf(p, std::ios::binary); lf.write(reinterpret_cast<const char*>(x.data()), x.size() * 4); }
        if (const char* p = getenv("LATO2_LATENT_IN")) { std::ifstream lf(p, std::ios::binary); lf.read(reinterpret_cast<char*>(x.data()), x.size() * 4); if (!lf) throw std::runtime_error("LATO2_LATENT_IN: short file"); }
        const Vertices vs = vvae_decode(m, active, x, threshold, [](const std::string& s) { printf("[lato2] vertex decode %s\n", s.c_str()); });
        const int64_t V = vs.cells.size();
        printf("[lato2] %lld vertices (target %d) %.1fs\n", (long long)V, vertices, now() - t0);
        if (V < 3) throw std::runtime_error("only " + std::to_string(V) + " vertices were generated");
        if (V > kMaxVertices) throw std::runtime_error(std::to_string(V) + " vertices exceed the topology model's limit of 10,000");

        const std::vector<float> tokens = voxel_encode(m, active);
        std::vector<float> z(V * kZ);
        for (auto& v : z) v = nd(rng);
        {
            // TopoFlowEulerSampler: t from 0 to 1, no guidance.
            TFlow tf(m, vs.cells, tokens);
            for (int s = 0; s < tsteps; ++s) {
                const float t = (float)s / tsteps, tn = (float)(s + 1) / tsteps;
                const std::vector<float> v = tf.forward(z, t);
                for (size_t i = 0; i < z.size(); ++i) z[i] += (tn - t) * v[i];
                printf("[lato2] topology flow %d/%d\n", s + 1, tsteps);
            }
        }
        for (auto& v : z) v /= 0.25f;                                           // latent_scale
        const auto edges = tvae_edges(m, vs.cells, z, edge_threshold);
        printf("[lato2] %zu edges %.1fs\n", edges.size(), now() - t0);

        std::ofstream o(out, std::ios::binary);
        const uint32_t oh[3] = { 1, (uint32_t)V, (uint32_t)edges.size() };
        o.write("LT2O", 4);
        o.write(reinterpret_cast<const char*>(oh), sizeof oh);
        for (const Coord& q : vs.cells) o.write(reinterpret_cast<const char*>(q.data()), 12);
        for (const auto& q : vs.offsets) o.write(reinterpret_cast<const char*>(q.data()), 12);
        for (const auto& e : edges) o.write(reinterpret_cast<const char*>(e.data()), 8);
        if (!o) throw std::runtime_error("can't write " + out);
        printf("[lato2] done %lld vertices, %zu edges, %.0fs\n", (long long)V, edges.size(), now() - t0);
        m.free();
    } catch (const std::exception& e) {
        fprintf(stderr, "lato2-cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
