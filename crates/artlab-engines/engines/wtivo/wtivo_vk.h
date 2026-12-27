// SPDX-License-Identifier: Apache-2.0
// The Vulkan push-relabel solver (wtivo_pr.comp) for the graph cut, after WTiVo's CUDA one (docs/watertight.md).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wtivo {

struct VkSolveStats {
    int local_steps = 8;         // WTiVo's default
    int relabel_period = 1024;   // in single-step rounds, as upstream counts it
    uint64_t rounds = 0, global_relabels = 0;
    double upload_s = 0, solve_s = 0;
    std::string device;
};

// Max-flow over n nodes with ≤ 4 arcs each (`nbr`: neighbour or −1, `res`: capacity per arc) and one net terminal
// capacity per node (`term` > 0 from the source, < 0 to the sink). `outside[i]` = 1 when node i can still reach the
// sink (the sink side of the minimum cut). Returns false when no Vulkan device with 64-bit atomics is found.
bool vk_push_relabel(uint32_t n, const std::vector<int32_t>& nbr, const std::vector<uint32_t>& res,
                     const std::vector<int32_t>& term, std::vector<uint8_t>& outside, int64_t& flow, VkSolveStats& st);

}  // namespace wtivo
