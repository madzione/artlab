// SPDX-License-Identifier: Apache-2.0
// wtivo-cli — WTiVo's driver (wtivo.py @ 7a0ac7c) as a C++ program for artlab (docs/watertight.md). Differences from upstream,
// on purpose: the mesh is scaled into the unit cube uniformly (upstream stretches each axis) and mapped back exactly
// (upstream re-fits bounding boxes); capacities scale with the grid (`--cap-scale`, upstream's fixed 1e7 rounds a
// voxel-sized face to 1–2 at 1536); the max-flow runs on the CPU; Pixal3D's dumps are read and written directly.
//
//   wtivo-cli --in MESH [--post DUMP] --out OUT [--obj OBJ] [--res R] [--final-res R] [--points N]
//             [--lambda-fill T] [--iso VOXELS] [--components auto|keep_all|largest] [--threads N] [--cap-scale S]
//
// MESH: a raw decode (`TRELLIS_DUMP_DECMESH`: i32 V,F; f32 verts; i32 faces), a post dump (i32 V,F,Mv,res; …, the
// mesh part is used) or an .obj. With --post, OUT is a post dump: the new mesh plus DUMP's voxel PBR, for
// `post-replay --no-weld --no-fill --no-remesh`. Without, OUT is a raw mesh file like MESH.

#include "wtivo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace wtivo;
using Clock = std::chrono::steady_clock;

namespace {

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

double peak_gib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / (1024.0 * 1024.0);
    return 0;
}

struct Header { int32_t V = 0, F = 0, Mv = 0, res = 0; };

bool ends_with(const std::string& s, const char* e) {
    const size_t n = std::strlen(e);
    return s.size() >= n && s.compare(s.size() - n, n, e) == 0;
}

struct FileGuard {
    FILE* f = nullptr;
    explicit FileGuard(FILE* fp) : f(fp) {}
    ~FileGuard() { if (f) std::fclose(f); }
    FileGuard(const FileGuard&) = delete;
    FileGuard& operator=(const FileGuard&) = delete;
    int close() {
        FILE* fp = f;
        f = nullptr;
        return fp ? std::fclose(fp) : 0;
    }
};

void read_exact(FILE* f, void* p, size_t bytes, const std::string& path) {
    if (bytes > 0 && std::fread(p, 1, bytes, f) != bytes) throw std::runtime_error("short read: " + path);
}

void write_exact(FILE* f, const void* p, size_t bytes, const std::string& path) {
    if (bytes > 0 && std::fwrite(p, 1, bytes, f) != bytes) throw std::runtime_error("short write: " + path);
}

// A raw decode or a post dump, told apart by the file size.
Mesh read_bin(const std::string& path, Header& h) {
    FileGuard fg(std::fopen(path.c_str(), "rb"));
    if (!fg.f) throw std::runtime_error("cannot open " + path);
    if (std::fseek(fg.f, 0, SEEK_END) != 0) throw std::runtime_error("cannot seek " + path);
    const long size = std::ftell(fg.f);
    if (size < 8) throw std::runtime_error("truncated file: " + path);
    if (std::fseek(fg.f, 0, SEEK_SET) != 0) throw std::runtime_error("cannot seek " + path);
    int32_t vf[2];
    read_exact(fg.f, vf, 8, path);
    h.V = vf[0];
    h.F = vf[1];
    if (h.V < 0 || h.F < 0) throw std::runtime_error(path + ": negative mesh counts");
    const int64_t raw = 8LL + 12LL * h.V + 12LL * h.F;
    if ((int64_t)size != raw) {
        int32_t mr[2];
        read_exact(fg.f, mr, 8, path);
        h.Mv = mr[0];
        h.res = mr[1];
        if (h.Mv < 0 || (int64_t)size != raw + 8LL + 36LL * h.Mv)
            throw std::runtime_error(path + ": neither a raw mesh nor a post dump");
    }
    Mesh m;
    m.v.resize((size_t)h.V * 3);
    m.f.resize((size_t)h.F * 3);
    read_exact(fg.f, m.v.data(), m.v.size() * 4, path);
    read_exact(fg.f, m.f.data(), m.f.size() * 4, path);
    for (int32_t idx : m.f) {
        if (idx < 0 || idx >= h.V) throw std::runtime_error(path + ": face index out of range");
    }
    return m;
}

Mesh read_obj(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Mesh m;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string tag;
        s >> tag;
        if (tag == "v") {
            float x, y, z;
            if (s >> x >> y >> z) m.v.insert(m.v.end(), {x, y, z});
        } else if (tag == "f") {
            std::vector<int32_t> poly;
            std::string w;
            const int64_t nv = (int64_t)m.V();
            while (s >> w) {
                const int64_t raw = std::strtoll(w.c_str(), nullptr, 10);
                const int64_t idx = raw < 0 ? nv + raw : raw - 1;
                if (idx < 0 || idx >= nv) throw std::runtime_error(path + ": OBJ face index out of range");
                poly.push_back((int32_t)idx);
            }
            for (size_t k = 2; k < poly.size(); ++k) m.f.insert(m.f.end(), {poly[0], poly[k - 1], poly[k]});
        }
    }
    return m;
}

void write_obj(const std::string& path, const Mesh& m) {
    FileGuard fg(std::fopen(path.c_str(), "w"));
    if (!fg.f) throw std::runtime_error("cannot write " + path);
    for (size_t i = 0; i < m.V(); ++i) std::fprintf(fg.f, "v %.7g %.7g %.7g\n", m.v[3*i], m.v[3*i+1], m.v[3*i+2]);
    for (size_t i = 0; i < m.F(); ++i) std::fprintf(fg.f, "f %d %d %d\n", m.f[3*i] + 1, m.f[3*i+1] + 1, m.f[3*i+2] + 1);
    if (std::ferror(fg.f) || fg.close() != 0) throw std::runtime_error("cannot write " + path);
}

// OUT: raw (V,F,verts,faces), or with `post` a post dump carrying post's voxel PBR block.
void write_out(const std::string& path, const Mesh& m, const std::string& post) {
    const std::string part = path + ".part";
    try {
        FileGuard fg(std::fopen(part.c_str(), "wb"));
        if (!fg.f) throw std::runtime_error("cannot write " + path);
        const int32_t vf[2] = {(int32_t)m.V(), (int32_t)m.F()};
        write_exact(fg.f, vf, sizeof(vf), path);
        if (!post.empty()) {
            Header h;
            read_bin(post, h);  // checks the file
            if (h.Mv == 0 && h.res == 0) throw std::runtime_error(post + " is not a post dump");
            const int32_t mr[2] = {h.Mv, h.res};
            write_exact(fg.f, mr, sizeof(mr), path);
            write_exact(fg.f, m.v.data(), m.v.size() * 4, path);
            write_exact(fg.f, m.f.data(), m.f.size() * 4, path);
            FileGuard pg(std::fopen(post.c_str(), "rb"));
            if (!pg.f) throw std::runtime_error("cannot open " + post);
            if (std::fseek(pg.f, 16L + 12L * h.V + 12L * h.F, SEEK_SET) != 0)
                throw std::runtime_error("cannot seek " + post);
            std::vector<char> buf(1 << 20);
            size_t n;
            while ((n = std::fread(buf.data(), 1, buf.size(), pg.f)) > 0) write_exact(fg.f, buf.data(), n, path);
            if (std::ferror(pg.f)) throw std::runtime_error("read error: " + post);
        } else {
            write_exact(fg.f, m.v.data(), m.v.size() * 4, path);
            write_exact(fg.f, m.f.data(), m.f.size() * 4, path);
        }
        if (std::ferror(fg.f) || fg.close() != 0) throw std::runtime_error("cannot write " + path);
        if (std::rename(part.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot write " + path);
    } catch (...) {
        std::remove(part.c_str());
        throw;
    }
}

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "usage: wtivo-cli --in MESH [--post DUMP] --out OUT [--obj OBJ] [--res R] [--final-res R]\n"
                 "                 [--points N] [--lambda-fill T] [--iso VOXELS] [--components auto|keep_all|largest]\n"
                 "                 [--threads N] [--cap-scale S] [--feature-weight W] [--solver auto|vulkan|cpu|check]\n");
    std::exit(2);
}

}  // namespace

Mesh read_any(const std::string& path) {
    Header h;
    return ends_with(path, ".obj") ? read_obj(path) : read_bin(path, h);
}

// How far A's vertices lie from B's surface, in voxels of a `res` grid over Pixal3D's unit cube (docs/watertight.md step 1).
int measure(const std::string& a_path, const std::string& b_path, int res, int threads, const std::string& far_obj) {
    const Mesh a = read_any(a_path), b = read_any(b_path);
    const double vox = 1.0 / res, band = 8.0;
    SparseUDF udf(b.v, b.f, vox, (float)band, threads, false);
    std::vector<float> d = udf.sample(a.v, threads);
    if (d.empty()) {
        std::printf("[measure] %s has no vertices\n", a_path.c_str());
        return 0;
    }
    if (!far_obj.empty()) {  // A's faces more than 2 voxels from B (new surface), for a look
        Mesh far;
        std::vector<int32_t> remap(a.V(), -1);
        for (size_t i = 0; i < a.F(); ++i) {
            if (!(d[a.f[3*i]] > 2 * vox && d[a.f[3*i+1]] > 2 * vox && d[a.f[3*i+2]] > 2 * vox)) continue;
            for (int k = 0; k < 3; ++k) {
                int32_t& r = remap[(size_t)a.f[3*i+k]];
                if (r < 0) { r = (int32_t)far.V(); for (int c = 0; c < 3; ++c) far.v.push_back(a.v[3*(size_t)a.f[3*i+k] + c]); }
                far.f.push_back(r);
            }
        }
        write_obj(far_obj, far);
    }
    double sum = 0;
    size_t over1 = 0, over2 = 0, beyond = 0;
    for (auto& x : d) {
        x = (float)(x / vox);
        sum += x;
        over1 += x > 1.0;
        over2 += x > 2.0;
        beyond += x >= band - 0.01;
    }
    std::sort(d.begin(), d.end());
    auto q = [&](double p) { return d[std::min(d.size() - 1, (size_t)(p * d.size()))]; };
    const double n = (double)d.size();
    std::printf("[measure] %s -> %s (voxel 1/%d): mean %.3f, median %.3f, p95 %.3f, p99 %.3f, max %.2f | >1 vox %.2f%%, >2 vox %.3f%%, >=%g vox %.4f%%\n",
                a_path.c_str(), b_path.c_str(), res, sum / n, q(0.5), q(0.95), q(0.99), d.back(), 100.0 * over1 / n,
                100.0 * over2 / n, band, 100.0 * beyond / n);
    if (bad_edges(b.f) == 0) {  // closed: say which side the far vertices are on
        SparseUDF sdf(b.v, b.f, vox, (float)band, threads, true);
        const std::vector<float> s = sdf.sample(a.v, threads);
        size_t far_in = 0, far_out = 0;
        for (float x : s) { if (x / vox < -2.0) ++far_in; else if (x / vox > 2.0) ++far_out; }
        std::printf("[measure] more than 2 voxels inside B: %.3f%%, outside B: %.3f%%\n", 100.0 * far_in / n, 100.0 * far_out / n);
    }
    return 0;
}

int main(int argc, char** argv) try {
    if (argc >= 5 && std::string(argv[1]) == "--measure" && std::string(argv[3]) == "--against") {
        const int res = argc >= 7 && std::string(argv[5]) == "--res" ? std::atoi(argv[6]) : 1536;
        const std::string far = argc >= 9 && std::string(argv[7]) == "--far" ? argv[8] : "";
        return measure(argv[2], argv[4], res, (int)std::thread::hardware_concurrency(), far);
    }
    std::string in, post, out, obj, components = "auto";
    int res = 0, final_res = 0, threads = (int)std::thread::hardware_concurrency();
    size_t points = 12000000;
    std::string solver = "auto";
    double fill = 20.0, iso_vox = 0.0  /* λ_fill 20: CelloCut's default; 10 (WTiVo standalone) webs pockets shut, docs/watertight.md#measured */, cap_scale = 0.0, feature_weight = 1.5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "--in") in = next();
        else if (a == "--post") post = next();
        else if (a == "--out") out = next();
        else if (a == "--obj") obj = next();
        else if (a == "--res") res = std::atoi(next().c_str());
        else if (a == "--final-res") final_res = std::atoi(next().c_str());
        else if (a == "--points") points = (size_t)std::atoll(next().c_str());
        else if (a == "--lambda-fill") fill = std::atof(next().c_str());
        else if (a == "--iso") iso_vox = std::atof(next().c_str());
        else if (a == "--components") components = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--cap-scale") cap_scale = std::atof(next().c_str());
        else if (a == "--feature-weight") feature_weight = std::atof(next().c_str());
        else if (a == "--solver") solver = next();
        else usage();
    }
    if (in.empty() || (out.empty() && obj.empty())) usage();
    if (components != "auto" && components != "keep_all" && components != "largest") usage();
    const auto t_all = Clock::now();

    Header h;
    Mesh m = ends_with(in, ".obj") ? read_obj(in) : read_bin(in, h);
    if (!post.empty() && res == 0) { Header ph; read_bin(post, ph); res = ph.res; }
    if (res == 0) res = h.res ? h.res : 1536;
    if (final_res == 0) final_res = res;
    if (res < 16 || final_res < 16 || points < 4) usage();
    std::printf("[wtivo] input V=%zu F=%zu | res %d, final %d, points %zu, lambda_fill %g, threads %d\n", m.V(), m.F(),
                res, final_res, points, fill, threads);

    // Uniform scale into [eps, 1 − eps]³ (upstream: per axis).
    const double eps = 1.0 / res;
    double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
    for (size_t i = 0; i < m.V(); ++i)
        for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], (double)m.v[3*i+k]); mx[k] = std::max(mx[k], (double)m.v[3*i+k]); }
    const double span = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]});
    if (!(span > 0)) throw std::runtime_error("degenerate input");
    const double s = (1.0 - 2.0 * eps) / span;
    for (size_t i = 0; i < m.V(); ++i)
        for (int k = 0; k < 3; ++k) m.v[3*i+k] = (float)((m.v[3*i+k] - mn[k]) * s + eps);

    const FaithcOptions fo;
    // 1. thick unsigned field and the point budget on its 1-voxel level set
    auto t = Clock::now();
    auto thick = std::make_unique<SparseUDF>(m.v, m.f, 1.0 / (res - 1), 3.0f, threads, false);
    m = Mesh();
    std::printf("[wtivo] [1/6] thick field: %zu voxels, %.2f GiB, %.1fs\n", thick->active_voxels(),
                thick->memory_bytes() / 1073741824.0, since(t));
    std::fflush(stdout);
    t = Clock::now();
    BudgetStats bs;
    std::vector<double> pts = thick->point_budget(eps, points, fo, feature_weight, threads, bs);
    std::printf("[wtivo] [2/6] points: %zu candidates -> %zu (strong features %zu -> %zu), %.1fs\n", bs.candidates,
                bs.selected, bs.strong_before, bs.strong_after, since(t));
    std::fflush(stdout);

    // 2. Delaunay tetrahedra, labels from the thick field
    t = Clock::now();
    std::vector<int32_t> tets, nbrs;
    tetrahedralize(pts, threads, tets, nbrs);
    std::vector<uint8_t> labels = thick->tet_labels(pts, tets, eps - 1e-4, threads);
    thick.reset();
    size_t shell = 0;
    for (auto l : labels) shell += l == 0;
    std::printf("[wtivo] [3/6] tetrahedra: %zu (%zu shell), %.1fs\n", tets.size() / 4, shell, since(t));
    std::fflush(stdout);

    // 3. graph cut
    if (cap_scale <= 0) cap_scale = 64.0 * (res - 1.0) * (res - 1.0);  // a voxel-sized face ≈ 27
    CutStats cs;
    if (solver != "auto" && solver != "cpu" && solver != "vulkan" && solver != "check") usage();
    graph_cut(pts, tets, nbrs, labels, fill, cap_scale, threads, solver, cs);
    std::printf("[wtivo] [4/6] graph cut (%s): %zu free nodes, %zu edges, source %zu, sink %zu | build %.1fs, solve %.1fs, flow %lld\n",
                cs.solver.c_str(), cs.free_nodes, cs.free_edges, cs.fixed_source, cs.fixed_sink, cs.build_s, cs.solve_s,
                (long long)cs.flow);
    std::fflush(stdout);
    t = Clock::now();
    Mesh cut = cut_surface(pts, tets, nbrs, labels);
    std::vector<double>().swap(pts);
    std::vector<int32_t>().swap(tets);
    std::vector<int32_t>().swap(nbrs);
    std::vector<uint8_t>().swap(labels);
    std::printf("[wtivo] [5/6] cut surface: V=%zu F=%zu, bad edges %zu, %.1fs\n", cut.V(), cut.F(), bad_edges(cut.f), since(t));
    std::fflush(stdout);
    if (cut.F() == 0) throw std::runtime_error("the graph cut kept nothing");

    // 4. signed field of the cut surface, FaithC contour
    t = Clock::now();
    const double fvox = 1.0 / (final_res - 1);
    auto thin = std::make_unique<SparseUDF>(cut.v, cut.f, fvox, 3.0f, threads, true);
    cut = Mesh();
    FaithcStats fs;
    Mesh fin = thin->faithc_mesh(iso_vox * fvox, fo, threads, fs);
    thin.reset();
    size_t bad = bad_edges(fin.f), pieces = 0;
    std::printf("[wtivo] [6/6] contour: V=%zu F=%zu, %zu cells (%zu split), bad edges %zu -> %zu -> %zu (fans %zu, caps %zu), %.1fs\n",
                fin.V(), fin.F(), fs.active_cells, fs.split_cells, fs.bad_before, fs.bad_after_split, fs.bad_final,
                fs.fan_duplicates, fs.loops_capped, since(t));
    if (components != "keep_all" && !(components == "auto" && bad == 0)) {
        Mesh big = largest_component(fin, &pieces);
        const size_t bad2 = bad_edges(big.f);
        if (components == "largest" || bad2 < bad) {
            std::printf("[wtivo] kept the largest of %zu pieces: F=%zu, bad edges %zu\n", pieces, big.F(), bad2);
            fin = std::move(big);
            bad = bad2;
        }
    }

    for (size_t i = 0; i < fin.V(); ++i)
        for (int k = 0; k < 3; ++k) fin.v[3*i+k] = (float)((fin.v[3*i+k] - eps) / s + mn[k]);
    if (!out.empty()) write_out(out, fin, post);
    if (!obj.empty()) write_obj(obj, fin);
    std::printf("[wtivo] watertight=%s bad_edges=%zu V=%zu F=%zu | peak RAM %.1f GiB\n", bad == 0 ? "yes" : "no", bad,
                fin.V(), fin.F(), peak_gib());
    std::printf("done in %.1fs\n", since(t_all));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "wtivo-cli: %s\n", e.what());
    return 1;
}
