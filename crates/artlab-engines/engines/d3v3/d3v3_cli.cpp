// d3v3-cli — Direct3D-V3 1.1 (DreamTechAI, MIT) for artlab (docs/model-and-refine.md#vecshape--direct3d-v3): a coarse mesh and its picture in, a detailed
// closed mesh out, through the 512 → 1024 → 1536 stages. Apache-2.0.
//
// usage: d3v3-cli --mesh COARSE.obj --out OUT.obj --stage 512=d3v3-512.gguf [--stage 1024=… --stage 1536=…]
//                 (--dino dinov3-vith16plus.gguf --image CUTOUT.png | --uncond)
//                 [--res 1536] [--steps 15] [--cfg 4] [--seed 2026] [--max-tokens 180000] [--faces 4000000]
//                 [--min-part RATIO] [--keep-stages PREFIX] [--host-skips-from 60000] [--gpu 0]
// The stages run up to --res, each one voxelising the previous stage's mesh. --uncond runs without the picture (the
// all-zero features upstream uses for guidance): for testing the port without the picture encoder.
// Progress lines start with "[d3v3]"; the last line is "[d3v3] done <vertices> vertices <faces> faces". The mesh
// lies in about [-0.5, 0.5]³ in the coarse mesh's frame (upstream's output).
#include "d3v3_dino.h"
#include "d3v3_dit.h"
#include "d3v3_image.h"
#include "d3v3_mesh.h"
#include "d3v3_nn.h"
#include "trellis_model.h"

#include "stb_image.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int usage(const char* a0) {
    fprintf(stderr, "usage: %s --mesh COARSE.obj --out OUT.obj --stage 512=F [--stage 1024=F --stage 1536=F] "
                    "(--dino F --image CUTOUT.png | --uncond) [--res 1536] [--steps 15] [--cfg 4] [--seed 2026] "
                    "[--max-tokens 180000] [--faces 4000000] [--min-part 0] [--keep-stages PREFIX] [--gpu 0]\n", a0);
    return 2;
}

struct Stage {
    int steps = 15;
    float cfg = 4.0f, lo = 0.1f, hi = 0.9f, threshold = 0.0f;
};

int json_num(const std::string& j, const std::string& key, double& out) {
    const size_t p = j.find("\"" + key + "\"");
    if (p == std::string::npos) return 0;
    const size_t colon = j.find(':', p + key.size() + 2);
    if (colon == std::string::npos) return 0;
    out = std::atof(j.c_str() + colon + 1);
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    std::string mesh_path, out, dino, image, keep;
    double min_part = 0;   // drop parts under this share of the faces before simplifying (0: keep all, as upstream)
    std::map<int, std::string> stages;
    int res = 1536, steps = 0, gpu = 0, faces = 4000000;
    float cfg = -1.0f;
    uint64_t seed = 2026;
    size_t max_tokens = 180000;
    int host_skips_from = 60000;
    bool uncond = false;
    try {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return argv[++i];
        };
        if (a == "--mesh") mesh_path = next();
        else if (a == "--out") out = next();
        else if (a == "--stage") {
            const std::string s = next();
            const size_t eq = s.find('=');
            if (eq == std::string::npos) return usage(argv[0]);
            stages[std::atoi(s.substr(0, eq).c_str())] = s.substr(eq + 1);
        } else if (a == "--dino") dino = next();
        else if (a == "--image") image = next();
        else if (a == "--uncond") uncond = true;
        else if (a == "--res") res = std::atoi(next().c_str());
        else if (a == "--steps") steps = std::atoi(next().c_str());
        else if (a == "--cfg") cfg = (float)std::atof(next().c_str());
        else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--max-tokens") max_tokens = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--faces") faces = std::atoi(next().c_str());
        else if (a == "--keep-stages") keep = next();
        else if (a == "--min-part") min_part = std::atof(next().c_str());
        else if (a == "--host-skips-from") host_skips_from = std::atoi(next().c_str());
        else if (a == "--gpu") gpu = std::atoi(next().c_str());
        else return usage(argv[0]);
    }
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    if (mesh_path.empty() || out.empty() || stages.empty() || (!uncond && (dino.empty() || image.empty())))
        return usage(argv[0]);
    try {
        const double t0 = now();
        d3v3::Mesh mesh = d3v3::read_obj(mesh_path);
        // The picture's features per stage size (each stage's config names it; upstream encodes once per stage).
        std::vector<uint8_t> rgba;
        int iw = 0, ih = 0;
        if (!uncond) {
            int n = 0;
            uint8_t* p = stbi_load(image.c_str(), &iw, &ih, &n, 4);
            if (!p) throw std::runtime_error("can't read " + image);
            rgba.assign(p, p + (size_t)iw * ih * 4);
            stbi_image_free(p);
        }
        std::map<int, std::pair<std::vector<float>, int>> feats;   // image size -> features, tokens
        if (!uncond) {
            const double td = now();
            trellis::Model dm = trellis::Model::load(dino, gpu);
            for (auto& [r, path] : stages) {
                if (r > res) break;
                const int S = r;   // image_size equals the stage resolution in 1.1's configs
                if (feats.count(S)) continue;
                int nt = 0;
                std::vector<float> f = d3v3::dinov3_features(dm, d3v3::d3v3_pixels(rgba.data(), iw, ih, S), S, &nt);
                double mean = 0, sq = 0;
                for (float v : f) { mean += v; sq += (double)v * v; }
                mean /= f.size();
                printf("      [d3v3] DINOv3 at %d: %d tokens, mean %.4f std %.4f\n", S, nt, mean, std::sqrt(sq / f.size() - mean * mean));
                feats[S] = { std::move(f), nt };
            }
            dm.free();
            printf("      [d3v3] picture features in %.1f s\n", now() - td);
        }
        printf("      [d3v3] coarse mesh: %zu vertices, %zu faces\n", mesh.nv(), mesh.nf());
        int si = 0;
        for (auto& [r, path] : stages) {
            if (r > res) break;
            const double ts = now();
            trellis::Model m = trellis::Model::load(path, gpu);
            Stage st;
            double v;
            if (json_num(m.config_json, "steps", v)) st.steps = (int)v;
            if (json_num(m.config_json, "guidance_scale", v)) st.cfg = (float)v;
            if (json_num(m.config_json, "mc_threshold", v)) st.threshold = (float)v;
            if (steps > 0) st.steps = steps;
            if (cfg >= 0) st.cfg = cfg;
            const d3v3::DitConfig dc = d3v3::DitConfig::from(m);
            float scale = 1;
            const auto coords = d3v3::mesh_patches(mesh, r, dc.patch, max_tokens, &scale);
            printf("      [d3v3] stage %d: %zu tokens (scale %.3f), %.1f s to voxelise\n", r, coords.size(), scale, now() - ts);
            d3v3::Denoiser den(m, coords, 16384, host_skips_from);
            if (!uncond) {
                double v2 = r;
                json_num(m.config_json, "image_size", v2);
                if (!feats.count((int)v2)) throw std::runtime_error("no picture features at " + std::to_string((int)v2));
                den.set_context(feats[(int)v2].first, feats[(int)v2].second);
            }
            const int P3 = dc.patch * dc.patch * dc.patch;
            std::vector<float> lat = d3v3::randn((size_t)P3 * coords.size(), seed + 1000 * si);
            const double tl = now();
            for (int i = 0; i < st.steps; ++i) {
                const float t = (float)i / st.steps, tn = (float)(i + 1) / st.steps;
                std::vector<float> x = den.forward(lat, t, !uncond);
                const bool guide = !uncond && st.cfg != 1.0f && t < st.hi && (st.lo == 0 || t > st.lo);
                if (guide) {
                    const std::vector<float> u = den.forward(lat, t, false);
                    for (size_t k = 0; k < x.size(); ++k) x[k] = u[k] + st.cfg * (x[k] - u[k]);
                }
                const std::vector<float> noise = d3v3::randn(x.size(), seed + 1000 * si + i + 1);
                for (size_t k = 0; k < x.size(); ++k) {
                    const float o = std::min(1.0f, std::max(-1.0f, x[k]));
                    lat[k] = o * tn + (1 - tn) * noise[k];
                }
                d3v3::progress(("stage " + std::to_string(r)).c_str(), i + 1, st.steps);
            }
            printf("      [d3v3] stage %d: %d steps in %.1f s (persistent %.0f MB, graphs %.0f MB)\n", r, st.steps,
                   now() - tl, den.persistent_bytes() / 1048576.0, den.graph_peak() / 1048576.0);
            double mn = 1e9, mx = -1e9, mean = 0;
            for (float f : lat) { mn = std::min<double>(mn, f); mx = std::max<double>(mx, f); mean += f; }
            printf("      [d3v3] sdf min %.3f max %.3f mean %.4f\n", mn, mx, mean / lat.size());
            mesh = d3v3::sparse_sdf_mesh(lat, coords, r, dc.patch, st.threshold);
            d3v3::fill_holes(mesh, 0.30);
            if (d3v3::signed_volume(mesh) < 0)
                for (size_t t = 0; t < mesh.nf(); ++t) std::swap(mesh.f[t * 3 + 1], mesh.f[t * 3 + 2]);
            const d3v3::Health h = d3v3::health(mesh);
            printf("      [d3v3] stage %d mesh: %zu vertices, %zu faces (open %zu, non-manifold %zu, parts %zu), %.1f s\n",
                   r, mesh.nv(), mesh.nf(), h.open, h.nonmanifold, h.components, now() - ts);
            if (!keep.empty()) d3v3::write_obj(mesh, keep + "-" + std::to_string(r) + ".obj");
            m.free();
            ++si;
        }
        if (min_part > 0) {
            const size_t before = d3v3::health(mesh).components;
            mesh = d3v3::drop_small_parts(mesh, min_part);
            printf("      [d3v3] parts under %.2f %% of the faces dropped: %zu of %zu kept\n", 100 * min_part,
                   d3v3::health(mesh).components, before);
        }
        if (faces > 0 && (int)mesh.nf() > faces) mesh = d3v3::simplify(mesh, faces);
        d3v3::write_obj(mesh, out);
        printf("      [d3v3] total %.1f s\n", now() - t0);
        printf("[d3v3] done %zu vertices %zu faces\n", mesh.nv(), mesh.nf());
    } catch (const std::exception& e) {
        fprintf(stderr, "d3v3-cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
