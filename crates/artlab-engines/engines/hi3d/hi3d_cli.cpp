// hi3d-cli — Hi3D v1.0 mesh refinement for artlab (docs/model-and-refine.md#hi3d): a cut-out picture and a coarse mesh in, a finer mesh out.
// Apache-2.0; ports Hi3D v1.0 (Hi3D Open License Agreement 1.0, OCEANO HK HOLDING LIMITED). Powered by Hi3D 1.0.
//
// usage: hi3d-cli --models DIR --image CUTOUT.png --mesh COARSE.obj --out REFINED.obj
//                 [--res 512|1024|1536] [--steps 25] [--euler] [--seed 0] [--faces N] [--ladder | --start-grid G] [--keep-passes DIR] [--gpu 0]
// DIR holds the GGUFs `artlab install hi3d` makes. Progress lines start with "[hi3d]"; the last line is
// "[hi3d] done <faces> faces, grids <g1>,<g2>,..." (the structure grids actually used).
#include "hi3d_cond.h"
#include "hi3d_decoder.h"
#include "hi3d_flow.h"
#include "hi3d_mesh.h"
#include "hi3d_sample.h"
#include "trellis_model.h"

#include "stb_image.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis { extern bool g_no_fa; }

namespace {

// Sparc3DTransformerConfig's latent statistics (identical in both released configs).
const float kLatentMean[32] = { -0.00155994f, 0.03314649f, -0.00307796f, 0.00630751f, -0.00835457f, -0.03860179f, 0.02528263f,
    0.03740620f, -0.06209833f, -0.00539356f, -0.02110271f, 0.05126001f, 0.00753371f, 0.02866821f, 0.02772475f, -0.02131735f,
    -0.02799912f, 0.01084617f, 0.03433723f, -0.00903100f, -0.00121899f, -0.01944244f, 0.01641873f, -0.01063657f, -0.01990618f,
    0.04856062f, 0.01747232f, -0.02387775f, 0.03216169f, -0.03732105f, -0.03730354f, -0.01948937f };
const float kLatentStd[32] = { 0.61686146f, 0.80115320f, 0.85489200f, 0.96384716f, 0.77005910f, 0.62859850f, 0.61541015f,
    0.74368310f, 0.62762610f, 1.01842280f, 0.77113867f, 0.62627990f, 0.68749195f, 0.62698966f, 0.75491240f, 0.61577400f,
    0.63780660f, 0.80406000f, 0.83846325f, 0.69120390f, 0.69227580f, 0.79321617f, 0.63475930f, 0.63848300f, 0.67194235f,
    0.73519380f, 0.84781533f, 0.93012910f, 0.62691440f, 0.67906080f, 0.65198770f, 0.77692040f };

const int kStructure[3] = { 64, 128, 192 };
const int kBudget[3] = { 80000, 90000, 110000 };
const int kTargetFaces[3] = { 1000000, 1000000, 2000000 };
constexpr size_t kDecodeCeiling = 12000000;      // DECODE_FEATURE_CEILING: no further pass above this

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int usage(const char* a0) {
    fprintf(stderr, "usage: %s --models DIR --image CUTOUT.png --mesh COARSE.obj --out OUT.obj [--res 512|1024|1536] "
                    "[--steps 25] [--euler] [--seed 0] [--faces N] [--ladder | --start-grid 64|128|192] [--keep-passes DIR] [--gpu 0]\n", a0);
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::string models, image, mesh_in, out, keep;
    int res = 1024, steps = 25, gpu = 0, faces = 0;   // faces 0: upstream's target (1 M, 2 M at 1536)
    int start = 0;                                     // 0: the target rung (see --ladder)
    unsigned seed = 0;
    bool heun = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--models") models = next();
        else if (a == "--image") image = next();
        else if (a == "--mesh") mesh_in = next();
        else if (a == "--out") out = next();
        else if (a == "--res") res = atoi(next().c_str());
        else if (a == "--steps") steps = atoi(next().c_str());
        else if (a == "--seed") seed = (unsigned)strtoul(next().c_str(), nullptr, 10);
        else if (a == "--keep-passes") keep = next();
        else if (a == "--gpu") gpu = atoi(next().c_str());
        else if (a == "--faces") faces = atoi(next().c_str());
        else if (a == "--euler") heun = false;
        else if (a == "--start-grid") start = atoi(next().c_str());   // refine_voxels: begin at 64, 128 or 192
        else if (a == "--ladder") start = 64;                          // upstream's full ladder from 64
        else return usage(argv[0]);
    }
    if (models.empty() || image.empty() || mesh_in.empty() || out.empty()) return usage(argv[0]);
    const int passes = res == 512 ? 1 : res == 1024 ? 2 : res == 1536 ? 3 : 0;
    if (!passes || steps <= 0) { fprintf(stderr, "--res must be 512, 1024 or 1536\n"); return 2; }
    trellis::g_no_fa = true;                           // flash attention is broken on RADV (docs/model-and-refine.md#flash-attention-is-off)
    setvbuf(stdout, nullptr, _IONBF, 0);
    const double t0 = now();
    try {
        // ---- conditioning ----
        int w, h, ch;
        unsigned char* px = stbi_load(image.c_str(), &w, &h, &ch, 4);
        if (!px) throw std::runtime_error("can't read " + image);
        const hi3d::Rgb prepared = hi3d::prepare_image(px, w, h);
        stbi_image_free(px);
        std::vector<float> cond;
        {
            trellis::Model dino = trellis::Model::load(models + "/dinov2-large.gguf", gpu);
            trellis::Model clip = trellis::Model::load(models + "/clip-vit-large-patch14-vision.gguf", gpu);
            cond = hi3d::condition(dino, clip, prepared);
            dino.free();
            clip.free();
        }
        const std::vector<float> zeros(cond.size(), 0.0f);
        printf("[hi3d] conditioning %.1fs\n", now() - t0);

        hi3d::Mesh mesh = hi3d::read_obj(mesh_in);
        if (mesh.nf() == 0) throw std::runtime_error("the input mesh has no faces");
        // Default: one pass at the target rung, voxelised from the coarse mesh (refine_voxels). Upstream climbs the
        // ladder from 64; fed our own pass-1 meshes, pass 2 terraced smooth skin, started from Pixal3D's model it
        // didn't (docs/model-and-refine.md#hi3d), and Pixal3D's models are detailed enough to start high.
        const int first = start == 0 ? passes - 1 : start == 192 ? 2 : start == 128 ? 1 : 0;
        if (first >= passes) throw std::runtime_error("--start-grid must be below the --res target");
        int grid = 0;
        std::vector<std::array<int, 3>> coords = hi3d::adaptive_voxelize(mesh, kStructure[first], kBudget[first], &grid);
        std::vector<int> grids = { grid };

        trellis::Model vae = trellis::Model::load(models + "/hi3d-vae.gguf", getenv("HI3D_DECODE_CPU") ? -1 : gpu);   // debug
        std::unique_ptr<trellis::Model> tf;
        int tf_res = 0;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int p = first; p < passes; ++p) {
            const double tp = now();
            const int want = p == 0 ? 512 : 1024;
            if (tf_res != want) {
                if (tf) tf->free();
                tf = std::make_unique<trellis::Model>(trellis::Model::load(models + "/hi3d-transformer-" + std::to_string(want) + ".gguf", gpu));
                tf_res = want;
            }
            if (const char* vd = getenv("HI3D_VOXDUMP")) {   // debug: the pass's voxels as text
                const std::string vp = std::string(vd) + "/pass" + std::to_string(p + 1) + ".vox";
                FILE* fv = fopen(vp.c_str(), "w");
                if (!fv) throw std::runtime_error("can't write " + vp);
                for (auto& c : coords) fprintf(fv, "%d %d %d\n", c[0], c[1], c[2]);
                fclose(fv);
                if (getenv("HI3D_VOXONLY")) { if (p + 1 >= passes) return 0; }
            }
            const int N = (int)coords.size();
            const hi3d::Schedule sched = hi3d::make_schedule(steps, N);
            const int evals = hi3d::count_evaluations(sched, heun);
            std::vector<float> x((size_t)32 * N);
            for (auto& v : x) v = nd(rng);
            std::vector<float> lat;
            {
                hi3d::Flow flow(*tf, coords, 2917);
                printf("[hi3d] pass %d/%d grid %d: %d voxels, %d tokens, %d evaluations\n", p + 1, passes, grid, N, flow.Nc(), evals);
                int done = 0;
                hi3d::Velocity f = [&](const std::vector<float>& xi, float t, bool pos) {
                    std::vector<float> v = flow.forward(xi, t, pos ? cond.data() : zeros.data());
                    printf("[hi3d] pass %d/%d evaluation %d/%d\n", p + 1, passes, ++done, evals);
                    return v;
                };
                // HI3D_LATENTS=DIR (debug): reuse a pass's latents from an earlier run with the same input, else save them
                const char* ld = getenv("HI3D_LATENTS");
                const std::string lf = ld ? std::string(ld) + "/pass" + std::to_string(p + 1) + "-" + std::to_string(N) + ".f32" : "";
                FILE* fin = ld ? fopen(lf.c_str(), "rb") : nullptr;
                if (fin) {
                    lat.resize(x.size());
                    if (fread(lat.data(), 4, lat.size(), fin) != lat.size()) throw std::runtime_error("short latents file");
                    fclose(fin);
                    printf("[hi3d] debug: latents from %s\n", lf.c_str());
                } else {
                    lat = hi3d::sample(f, std::move(x), sched, heun);
                    if (ld) {
                        FILE* fo = fopen(lf.c_str(), "wb");
                        if (!fo) throw std::runtime_error("can't write " + lf);
                        const bool ok = fwrite(lat.data(), 4, lat.size(), fo) == lat.size() && fclose(fo) == 0;
                        if (!ok) throw std::runtime_error("short write " + lf);
                    }
                }
            }
            tf->free();                                      // decoding needs the room (docs/model-and-refine.md#hi3d); reloaded for the next pass
            tf.reset();
            tf_res = 0;
            for (int i = 0; i < N; ++i)                  // channel-major [32, N]: element (c, i) at i * 32 + c
                for (int c = 0; c < 32; ++c) lat[(size_t)i * 32 + c] = lat[(size_t)i * 32 + c] * kLatentStd[c] + kLatentMean[c];
            const hi3d::Decoded dec = hi3d::decode(vae, coords, lat, grid, [&](int level, int pts) {
                printf("[hi3d] pass %d/%d decode level %d: %d points\n", p + 1, passes, level, pts);
            });
            mesh = hi3d::extract(dec);
            if (getenv("HI3D_DEBUG")) {
                size_t agree = 0;
                for (size_t k = 0; k < dec.sdf.size(); ++k) agree += (dec.sign_logits[k] >= 0) == (dec.sdf[k] >= 0);
                const hi3d::Health hh = hi3d::health(mesh);
                printf("[hi3d] debug: sign/sdf agreement %.3f, before fill: %zu open edges, %zu non-manifold, %zu components\n",
                       (double)agree / dec.sdf.size(), hh.open, hh.nonmanifold, hh.components);
            }
            if (mesh.nf() == 0) throw std::runtime_error("mesh extraction produced an empty isosurface");
            hi3d::fill_holes(mesh);
            printf("[hi3d] pass %d/%d done in %.0fs: %zu decoded points, %zu faces\n", p + 1, passes, now() - tp, dec.coords.size(), mesh.nf());
            if (!keep.empty()) hi3d::write_obj(mesh, keep + "/pass" + std::to_string(p + 1) + ".obj");
            if (p + 1 < passes) {
                if (dec.coords.size() > kDecodeCeiling) throw std::runtime_error("decoded feature ceiling exceeded before another pass");
                coords = hi3d::adaptive_voxelize(mesh, kStructure[p + 1], kBudget[p + 1], &grid);
                grids.push_back(grid);
            }
        }
        if (tf) tf->free();
        vae.free();
        mesh = hi3d::postprocess(mesh, faces > 0 ? faces : kTargetFaces[passes - 1]);
        hi3d::write_obj(mesh, out);
        std::string g;
        for (int v : grids) g += (g.empty() ? "" : ",") + std::to_string(v);
        printf("[hi3d] done %zu faces, grids %s, %.0fs\n", mesh.nf(), g.c_str(), now() - t0);
    } catch (const std::exception& e) {
        fprintf(stderr, "hi3d-cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
