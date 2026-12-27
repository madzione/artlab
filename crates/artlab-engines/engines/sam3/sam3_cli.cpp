// sam3-cli: artlab's front end to sam3.cpp (docs/image-studio.md#extract).
//
//   sam3-cli --model FILE --commands FILE --answers FILE [--threshold 0.5] [--backend gpu|cpu]
//
// The commands are lines, their fields split by tabs:
//   image  PATH                                  read and encode a picture (upright)
//   find   PREFIX  WORDS                         every instance the words name -> PREFIX-1.png, PREFIX-2.png ...
//   pick   PREFIX  [+x,y | -x,y | =x0,y0,x1,y1]...  one thing by clicks (on it, not on it) or a box, in pixels -> PREFIX-1.png;
//                                                  a single click gives up to three readings, the biggest first
//
// Each answers with one JSON line; {"error": "..."} doesn't end the program. Masks are the model's own cells (288 x 288, whatever
// the picture's shape), 8-bit grey, 128 and up inside.
#include "sam3.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "stb_image_write.h"

static FILE * out = nullptr;  // the answers

using Clock = std::chrono::steady_clock;

static std::vector<std::string> fields(const std::string & line) {
    std::vector<std::string> out;
    size_t a = 0;
    for (size_t b; (b = line.find('\t', a)) != std::string::npos; a = b + 1) out.push_back(line.substr(a, b - a));
    out.push_back(line.substr(a));
    return out;
}

static std::string quoted(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    return o + "\"";
}

static void fail(const std::string & why) {
    fprintf(out, "{\"error\": %s}\n", quoted(why).c_str());
    fflush(out);
}

static bool inside(const sam3_mask & m, size_t i) { return m.data[i] >= 128; }

// How much two masks share of what both cover. Two detections of one thing overlap almost wholly; two people side by side
// hardly at all, though their boxes do.
static float overlap(const sam3_mask & a, const sam3_mask & b) {
    size_t both = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        const bool x = inside(a, i), y = inside(b, i);
        both += x && y; na += x; nb += y;
    }
    const size_t of = na + nb - both;
    return of ? (float) both / of : 0.0f;
}

static void answer(const std::vector<sam3_detection> & found, const std::string & prefix, Clock::time_point t0) {
    std::string items;
    for (size_t k = 0; k < found.size(); ++k) {
        const auto & m = found[k].mask;
        const std::string file = prefix + "-" + std::to_string(k + 1) + ".png";
        if (!stbi_write_png(file.c_str(), m.width, m.height, 1, m.data.data(), m.width)) return fail("could not write " + file);
        char b[48];
        snprintf(b, sizeof b, ", \"score\": %.4f}", found[k].score);
        items += (k ? ", {\"mask\": " : "{\"mask\": ") + quoted(file) + b;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    fprintf(out, "{\"found\": [%s], \"ms\": %.0f}\n", items.c_str(), ms);
    fflush(out);
}

int main(int argc, char ** argv) {
    sam3_params params;
    unsigned hw = std::thread::hardware_concurrency();
    params.n_threads = (int) std::max(1u, std::min(8u, hw ? hw : 4u));
    float threshold = 0.5f;
    std::string commands, answers;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--model")) params.model_path = argv[i + 1];
        else if (!strcmp(argv[i], "--commands")) commands = argv[i + 1];
        else if (!strcmp(argv[i], "--answers")) answers = argv[i + 1];
        else if (!strcmp(argv[i], "--threshold")) threshold = (float) atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--backend")) params.use_gpu = strcmp(argv[i + 1], "cpu") != 0;
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    std::ifstream in(commands);
    if (params.model_path.empty() || !in || !(out = fopen(answers.c_str(), "w"))) {
        fprintf(stderr, "usage: sam3-cli --model FILE --commands FILE --answers FILE [--threshold 0.5] [--backend gpu|cpu]\n");
        return 2;
    }

    auto t0 = Clock::now();
    auto model = sam3_load_model(params);
    if (!model) { fail("could not load the model"); return 1; }
    auto state = sam3_create_state(*model, params);
    if (!state) { fail("not enough memory for the model"); return 1; }
    fprintf(out, "{\"ready\": true, \"ms\": %.0f}\n", std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    fflush(out);

    bool have = false;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        printf("[sam3] %s\n", line.substr(0, line.find('\t')).c_str());
        fflush(stdout);
        const auto f = fields(line);
        t0 = Clock::now();
        if (f[0] == "image" && f.size() == 2) {
            const auto img = sam3_load_image(f[1]);
            have = !img.data.empty() && sam3_encode_image(*state, *model, img);
            if (!have) { fail("could not read " + f[1]); continue; }
            fprintf(out, "{\"image\": [%d, %d], \"ms\": %.0f}\n", img.width, img.height,
                   std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            fflush(out);
        } else if (!have) {
            fail("no picture yet");
        } else if (f[0] == "find" && f.size() == 3) {
            sam3_pcs_params p;
            p.text_prompt = f[2];
            p.score_threshold = threshold;
            p.nms_threshold = 1.0f;  // boxes of neighbours overlap; masks are compared below instead
            auto r = sam3_segment_pcs(*state, *model, p);
            std::stable_sort(r.detections.begin(), r.detections.end(), [](const auto & a, const auto & b) { return a.score > b.score; });
            std::vector<sam3_detection> kept;
            for (auto & d : r.detections) {
                const bool again = std::any_of(kept.begin(), kept.end(), [&](const auto & k) { return overlap(k.mask, d.mask) > 0.5f; });
                if (!again && std::any_of(d.mask.data.begin(), d.mask.data.end(), [](uint8_t v) { return v >= 128; })) kept.push_back(std::move(d));
            }
            answer(kept, f[1], t0);
        } else if (f[0] == "pick" && f.size() >= 3) {
            sam3_pvs_params p;
            bool good = true;
            for (size_t i = 2; i < f.size(); ++i) {
                float a, b, c, d;
                if (f[i][0] == '+' && sscanf(f[i].c_str() + 1, "%f,%f", &a, &b) == 2) p.pos_points.push_back({a, b});
                else if (f[i][0] == '-' && sscanf(f[i].c_str() + 1, "%f,%f", &a, &b) == 2) p.neg_points.push_back({a, b});
                else if (f[i][0] == '=' && sscanf(f[i].c_str() + 1, "%f,%f,%f,%f", &a, &b, &c, &d) == 4) { p.box = {a, b, c, d}; p.use_box = true; }
                else good = false;
            }
            if (!good) { fail("pick takes +x,y -x,y or =x0,y0,x1,y1"); continue; }
            // One click can mean a button, a jacket or its wearer: the model's three readings are all answered, the biggest first.
            p.multimask = p.pos_points.size() + p.neg_points.size() == 1 && !p.use_box;
            auto r = sam3_segment_pvs(*state, *model, p);
            if (r.detections.empty()) { fail("nothing found there"); continue; }
            const auto size = [](const sam3_mask & m) { return std::count_if(m.data.begin(), m.data.end(), [](uint8_t v) { return v >= 128; }); };
            std::sort(r.detections.begin(), r.detections.end(), [&](const auto & a, const auto & b) { return size(a.mask) > size(b.mask); });
            answer(r.detections, f[1], t0);
        } else {
            fail("unknown command " + f[0]);
        }
    }
    fclose(out);
    return 0;
}
