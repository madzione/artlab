// vecshape-cli — VecShape (DreamTechAI, MIT) for artlab (docs/model-and-refine.md#vecshape--direct3d-v3): a cut-out picture in, a closed coarse mesh out.
// Apache-2.0.
//
// usage: vecshape-cli --dino dinov2-large.gguf --dit vecshape-dit.gguf --decoder vecshape-decoder.gguf
//                     --image CUTOUT.png --out COARSE.obj [--steps 50] [--cfg 5] [--seed 2026] [--res 512]
//                     [--faces N] [--rgb] [--latents-out F] [--latents-in F] [--gpu 0]
// The picture is an RGBA cut-out (BEN3's). DINOv2 gets it in BGR order, as upstream's own chain feeds it (spike F,
// docs/model-and-refine.md#refine-detail: the ramen bowl's contents appear only in BGR); --rgb flips that for tests.
// Progress lines start with "[d3v3]"; the last line is
// "[d3v3] done <vertices> vertices <faces> faces". The mesh lies in [-1.01, 1.01]³, y up, as upstream's.
#include "d3v3_mesh.h"
#include "d3v3_nn.h"
#include "vecshape.h"
#include "trellis_model.h"

#include "stb_image.h"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int usage(const char* a0) {
    fprintf(stderr, "usage: %s --dino F --dit F --decoder F --image CUTOUT.png --out OUT.obj [--steps 50] [--cfg 5] "
                    "[--seed 2026] [--res 512] [--faces N] [--rgb] [--latents-out F] [--latents-in F] [--gpu 0]\n", a0);
    return 2;
}

std::vector<float> read_f32(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) throw std::runtime_error("can't read " + p);
    fseek(f, 0, SEEK_END);
    std::vector<float> v(ftell(f) / 4);
    fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 4, v.size(), f) != v.size()) throw std::runtime_error("short read " + p);
    fclose(f);
    return v;
}

void write_f32(const std::string& p, const std::vector<float>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) throw std::runtime_error("can't write " + p);
    fwrite(v.data(), 4, v.size(), f);
    fclose(f);
}

} // namespace

int main(int argc, char** argv) {
    std::string dino, dit, decoder, image, out, lat_out, lat_in;
    int gpu = 0, faces = 0;
    bool bgr = true;
    vecshape::Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--dino") dino = next();
        else if (a == "--dit") dit = next();
        else if (a == "--decoder") decoder = next();
        else if (a == "--image") image = next();
        else if (a == "--out") out = next();
        else if (a == "--steps") o.steps = atoi(next().c_str());
        else if (a == "--cfg") o.cfg = (float)atof(next().c_str());
        else if (a == "--seed") o.seed = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--res") o.resolution = atoi(next().c_str());
        else if (a == "--faces") faces = atoi(next().c_str());
        else if (a == "--bgr") bgr = true;
        else if (a == "--rgb") bgr = false;
        else if (a == "--latents-out") lat_out = next();
        else if (a == "--latents-in") lat_in = next();
        else if (a == "--gpu") gpu = atoi(next().c_str());
        else return usage(argv[0]);
    }
    if (decoder.empty() || out.empty() || (lat_in.empty() && (dino.empty() || dit.empty() || image.empty()))) return usage(argv[0]);
    try {
        const double t0 = now();
        std::vector<float> latents;
        if (!lat_in.empty()) {
            latents = read_f32(lat_in);
            o.latents = (int)(latents.size() / 64);
        } else {
            int w, h, ch;
            unsigned char* px = stbi_load(image.c_str(), &w, &h, &ch, 4);
            if (!px) throw std::runtime_error("can't load " + image);
            std::vector<float> chw = vecshape::prepare_pixels(px, w, h, 518, bgr);
            stbi_image_free(px);
            std::vector<float> cond;
            {
                trellis::Model m = trellis::Model::load(dino, gpu);
                cond = vecshape::dinov2_encode(m, chw, 518);
                m.free();
            }
            printf("      [vecshape] picture %dx%d -> %zu tokens, %.1f s\n", w, h, cond.size() / 1024, now() - t0);
            trellis::Model m = trellis::Model::load(dit, gpu);
            latents = vecshape::sample(m, cond, (int)(cond.size() / 1024), o);
            m.free();
            if (!lat_out.empty()) write_f32(lat_out, latents);
        }
        double mean = 0, sq = 0;
        for (float v : latents) { mean += v; sq += (double)v * v; }
        mean /= latents.size();
        printf("      [vecshape] latents mean %.4f std %.4f\n", mean, std::sqrt(sq / latents.size() - mean * mean));
        trellis::Model dec = trellis::Model::load(decoder, gpu);
        const double t1 = now();
        std::vector<float> feats = vecshape::decode_features(dec, latents, o.latents);
        int side = 0;
        std::vector<float> grid = vecshape::sample_grid(dec, feats, o.latents, o, side);
        dec.free();
        printf("      [vecshape] decoder + grid %.1f s\n", now() - t1);
        const double t2 = now();
        d3v3::Mesh mesh = vecshape::extract(grid, side, o);
        grid.clear();
        grid.shrink_to_fit();
        const auto hl = d3v3::health(mesh);
        printf("      [vecshape] marching cubes: %zu vertices, %zu faces (open %zu, non-manifold %zu, parts %zu), %.1f s\n",
               mesh.nv(), mesh.nf(), hl.open, hl.nonmanifold, hl.components, now() - t2);
        if (faces > 0) mesh = d3v3::simplify(mesh, faces);
        d3v3::write_obj(mesh, out);
        printf("      [vecshape] total %.1f s\n", now() - t0);
        printf("[d3v3] done %zu vertices %zu faces\n", mesh.nv(), mesh.nf());
    } catch (const std::exception& e) {
        fprintf(stderr, "vecshape-cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
