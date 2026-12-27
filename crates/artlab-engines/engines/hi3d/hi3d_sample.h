// hi3d.cpp — Hi3D's flow-matching schedule and its Heun / Euler samplers (sparc3d/schedulers, docs/model-and-refine.md#hi3d).
// Apache-2.0, ports Hi3D v1.0 (Hi3D Open License 1.0).
#pragma once
#include <functional>
#include <vector>

namespace hi3d {

struct Schedule {
    std::vector<double> sigmas;      // steps + 1 values, sigma_min + (1 - sigma_min) * warped, ending at sigma_min
    std::vector<double> sigma_hats;  // steps values: the model times (sigma * (1 + gamma))
    double warp = 1.0;               // token-count warp factor
};

// FlowMatchSchedule.set_timesteps: linspace(1, 0) -> rational rescale (2) -> token warp, clamped to [1, 5], from
// `num_voxels` (the pass's voxel count before the transformer's patching) -> sigmas and inflated model times.
Schedule make_schedule(int steps, int num_voxels, double sigma_min = 0.002, double time_rescale = 2.0);

// effective_guidance_scale: 4 at t >= 1, 10 t^2 on [0.7, 1), 1 below (no negative pass needed there).
double guidance_scale(double t);

// One velocity: f(x, model_time = 1000 * sigma, positive?) -> v. The negative pass uses the all-zero condition.
using Velocity = std::function<std::vector<float>(const std::vector<float>& x, float model_time, bool positive)>;

// Runs the schedule from `x` (noise) to the clean latent. heun = FlowMatchHeunScheduler (two guided slopes per
// update), else FlowMatchEulerScheduler. on_step(i, steps) after each update. Returns the sample (still normalised).
std::vector<float> sample(const Velocity& f, std::vector<float> x, const Schedule& s, bool heun,
                          const std::function<void(int, int)>& on_step = {});

// Number of model evaluations `sample` will make (for progress and time estimates).
int count_evaluations(const Schedule& s, bool heun);

} // namespace hi3d
