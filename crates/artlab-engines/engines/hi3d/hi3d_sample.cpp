// hi3d.cpp — Hi3D's schedule and samplers (see hi3d_sample.h).
#include "hi3d_sample.h"

#include <algorithm>
#include <stdexcept>

namespace hi3d {

static double rational(double t, double f) { return f * t / (1.0 + (f - 1.0) * t); }

Schedule make_schedule(int steps, int num_voxels, double sigma_min, double time_rescale) {
    if (steps <= 0 || num_voxels <= 0) throw std::invalid_argument("make_schedule: steps and voxels must be positive");
    Schedule s;
    const double n = num_voxels;
    s.warp = std::clamp((19.0 * n - 20000.0) / (3.0 * n + 60000.0), 1.0, 5.0);
    std::vector<double> warped(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        const double base = i == steps ? 0.0 : 1.0 - (double)i / steps;
        warped[i] = rational(rational(base, time_rescale), s.warp);
        s.sigmas.push_back(sigma_min + (1.0 - sigma_min) * warped[i]);
    }
    for (int i = 0; i < steps; ++i) {
        const double gamma = warped[i] > 0.985 ? 0.04 : 0.002;
        s.sigma_hats.push_back(s.sigmas[i] * (1.0 + gamma));
    }
    return s;
}

double guidance_scale(double t) {
    if (t >= 1.0) return 4.0;
    if (t >= 0.7) return 10.0 * t * t;
    return 1.0;
}

// Pipeline._guided_velocity: positive only below t = 0.7, else neg + scale * (pos - neg).
static std::vector<float> guided(const Velocity& f, const std::vector<float>& x, double t) {
    std::vector<float> pos = f(x, (float)(1000.0 * t), true);
    if (t < 0.7) return pos;
    const std::vector<float> neg = f(x, (float)(1000.0 * t), false);
    const float g = (float)guidance_scale(t);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = neg[i] + g * (pos[i] - neg[i]);
    return pos;
}

std::vector<float> sample(const Velocity& f, std::vector<float> x, const Schedule& s, bool heun,
                          const std::function<void(int, int)>& on_step) {
    const int steps = (int)s.sigma_hats.size();
    for (int i = 0; i < steps; ++i) {
        const double t = s.sigma_hats[i], next = s.sigmas[i + 1];
        const float h = (float)(t - next);                  // step down to the next uninflated sigma
        const std::vector<float> v1 = guided(f, x, t);
        if (heun) {
            std::vector<float> pred(x.size());
            for (size_t k = 0; k < x.size(); ++k) pred[k] = x[k] - h * v1[k];
            const std::vector<float> v2 = guided(f, pred, next);
            for (size_t k = 0; k < x.size(); ++k) x[k] -= h * 0.5f * (v1[k] + v2[k]);
        } else {
            for (size_t k = 0; k < x.size(); ++k) x[k] -= h * v1[k];
        }
        if (on_step) on_step(i + 1, steps);
    }
    return x;
}

int count_evaluations(const Schedule& s, bool heun) {
    int n = 0;
    for (size_t i = 0; i < s.sigma_hats.size(); ++i) {
        n += s.sigma_hats[i] >= 0.7 ? 2 : 1;
        if (heun) n += s.sigmas[i + 1] >= 0.7 ? 2 : 1;
    }
    return n;
}

} // namespace hi3d
