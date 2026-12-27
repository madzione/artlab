// SPDX-License-Identifier: Apache-2.0
// Host side of the Vulkan push-relabel (wtivo_pr.comp): WTiVo's CUDA driver loop (gpu_push_relabel_fast.cu @
// 7a0ac7c) with Vulkan buffers and one dispatch per step. Raw Vulkan like pixal3d.cpp's QEM decimator.

#include "wtivo_vk.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef WTIVO_PR_SPV_HEADER
#error "WTIVO_PR_SPV_HEADER must point at the glslc -mfmt=c output"
#endif

namespace wtivo {
namespace {

const uint32_t kWtivoPrSpv[] =
#include WTIVO_PR_SPV_HEADER
;

#define VKCHK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) throw std::runtime_error(std::string("vulkan: ") + #x + " = " + std::to_string((int)r_)); } while (0)

enum : uint32_t { B_NBR, B_RES, B_TERM, B_EXC, B_HGT, B_QUE, B_QD, B_CTR, B_COUNT };

struct PC { uint32_t mode, n, cur, cur_count, source_h, inf_h, local_steps, pad; };
struct Ctr { uint32_t count[2]; int32_t error; uint32_t pad; uint64_t flow; };

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceSize size = 0; void* map = nullptr; };

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    bool atomic_ext = false;
    std::string name;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<Buf> bufs;

    ~Ctx() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            for (auto& b : bufs) { if (b.b) vkDestroyBuffer(dev, b.b, nullptr); if (b.m) vkFreeMemory(dev, b.m, nullptr); }
            if (fence) vkDestroyFence(dev, fence, nullptr);
            if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
            if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
            if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
            if (sm) vkDestroyShaderModule(dev, sm, nullptr);
            if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst) vkDestroyInstance(inst, nullptr);
    }

    bool init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "wtivo-cli";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        int best = -1;
        for (auto pd : devs) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;  // never llvmpipe
            VkPhysicalDeviceShaderAtomicInt64Features a64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &a64;
            vkGetPhysicalDeviceFeatures2(pd, &f2);
            if (!a64.shaderBufferInt64Atomics || !f2.features.shaderInt64) continue;
            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qs(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
            uint32_t qi = UINT32_MAX;
            for (uint32_t i = 0; i < qn; ++i) if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
            if (qi == UINT32_MAX) continue;
            const int rank = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
            if (rank <= best) continue;
            VkPhysicalDeviceMemoryProperties mp;
            vkGetPhysicalDeviceMemoryProperties(pd, &mp);
            uint32_t md = UINT32_MAX, mh = UINT32_MAX;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                const auto f = mp.memoryTypes[i].propertyFlags;
                if (md == UINT32_MAX && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) md = i;
                if (mh == UINT32_MAX && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) mh = i;
            }
            if (md == UINT32_MAX || mh == UINT32_MAX) continue;
            best = rank; phys = pd; qfam = qi; mem_props = mp; name = p.deviceName;
            uint32_t en = 0;
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr);
            std::vector<VkExtensionProperties> ex(en);
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, ex.data());
            atomic_ext = std::any_of(ex.begin(), ex.end(), [](auto& e) { return std::strcmp(e.extensionName, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0; });
        }
        if (!phys) return false;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkPhysicalDeviceShaderAtomicInt64Features a64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
        a64.shaderBufferInt64Atomics = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &a64;
        f2.features.shaderInt64 = VK_TRUE;
        const char* ext = VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        if (atomic_ext) { dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = &ext; }
        VKCHK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkDescriptorSetLayoutBinding b[B_COUNT];
        for (uint32_t i = 0; i < B_COUNT; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = B_COUNT; dlci.pBindings = b;
        VKCHK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VKCHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kWtivoPrSpv); smci.pCode = kWtivoPrSpv;
        VKCHK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
        cpci.layout = pl;
        VKCHK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, B_COUNT};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
        VKCHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VKCHK(vkAllocateDescriptorSets(dev, &dsai, &dset));
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpi.queueFamilyIndex = qfam;
        VKCHK(vkCreateCommandPool(dev, &cpi, nullptr, &cpool));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        VKCHK(vkAllocateCommandBuffers(dev, &cai, &cb));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHK(vkCreateFence(dev, &fci, nullptr, &fence));
        return true;
    }

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & required) == required) {
                return i;
            }
        }
        throw std::runtime_error("vulkan: no suitable memory type for buffer requirements");
    }

    Buf make(VkDeviceSize size, bool host) {
        Buf b;
        b.size = std::max<VkDeviceSize>(size, 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        try {
            VKCHK(vkCreateBuffer(dev, &bci, nullptr, &b.b));
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(dev, b.b, &req);
            const VkMemoryPropertyFlags want = host
                ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, want);
            VKCHK(vkAllocateMemory(dev, &mai, nullptr, &b.m));
            VKCHK(vkBindBufferMemory(dev, b.b, b.m, 0));
            if (host) VKCHK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map));
            bufs.push_back(b);
            return b;
        } catch (...) {
            if (b.m) vkFreeMemory(dev, b.m, nullptr);
            if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
            throw;
        }
    }

    void begin() {
        VKCHK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHK(vkBeginCommandBuffer(cb, &bi));
    }
    void submit() {
        VKCHK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCHK(vkQueueSubmit(queue, 1, &si, fence));
        VKCHK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VKCHK(vkResetFences(dev, 1, &fence));
    }
    void copy(const Buf& src, const Buf& dst, VkDeviceSize size) {
        begin();
        VkBufferCopy c{0, 0, size};
        vkCmdCopyBuffer(cb, src.b, dst.b, 1, &c);
        submit();
    }
    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    // One dispatch over `count` items (2D grid when it exceeds 65535 groups).
    void dispatch(PC pc, uint32_t count) {
        if (count == 0) return;
        const uint32_t groups = (count + 255) / 256;
        const uint32_t gx = std::min<uint32_t>(groups, 65535), gy = (groups + gx - 1) / gx;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cb, gx, gy, 1);
        barrier();
    }
};

template <class T>
void upload(Ctx& c, const Buf& dst, const T* data, size_t count) {
    const VkDeviceSize bytes = count * sizeof(T);
    Buf st = c.make(bytes, true);
    std::memcpy(st.map, data, bytes);
    c.copy(st, dst, bytes);
    vkDestroyBuffer(c.dev, st.b, nullptr);
    vkFreeMemory(c.dev, st.m, nullptr);
    c.bufs.pop_back();
}

}  // namespace

bool vk_push_relabel(uint32_t n, const std::vector<int32_t>& nbr, const std::vector<uint32_t>& res,
                     const std::vector<int32_t>& term, std::vector<uint8_t>& outside, int64_t& flow, VkSolveStats& st) {
    Ctx c;
    if (!c.init()) return false;
    st.device = c.name;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t source_h = n, inf_h = n + 1;
    Buf b[B_COUNT];
    b[B_NBR] = c.make(4ull * n * 4, false);
    b[B_RES] = c.make(4ull * n * 4, false);
    b[B_TERM] = c.make(4ull * n, false);
    b[B_EXC] = c.make(8ull * n, false);
    b[B_HGT] = c.make(4ull * n, false);
    b[B_QUE] = c.make(8ull * n, false);
    b[B_QD] = c.make(4ull * n, false);
    b[B_CTR] = c.make(sizeof(Ctr), true);
    VkDescriptorBufferInfo bi[B_COUNT];
    VkWriteDescriptorSet w[B_COUNT];
    for (uint32_t i = 0; i < B_COUNT; ++i) {
        bi[i] = {b[i].b, 0, VK_WHOLE_SIZE};
        w[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = c.dset; w[i].dstBinding = i; w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(c.dev, B_COUNT, w, 0, nullptr);
    upload(c, b[B_NBR], nbr.data(), nbr.size());
    upload(c, b[B_RES], res.data(), res.size());
    upload(c, b[B_TERM], term.data(), term.size());
    auto* ctr = static_cast<Ctr*>(b[B_CTR].map);
    std::memset(ctr, 0, sizeof(Ctr));
    st.upload_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const uint32_t steps = (uint32_t)std::clamp(st.local_steps, 1, 32);
    PC pc{0, n, 0, 0, source_h, inf_h, steps, 0};
    auto check = [&](const char* where) {
        if (ctr->error) throw std::runtime_error(std::string("vulkan push-relabel: invariant failed at ") + where + ", code " + std::to_string(ctr->error));
    };
    // Exact heights: BFS from the sink over residual arcs; the frontier lives in queue 0/1.
    auto global_relabel = [&]() {
        ctr->count[0] = ctr->count[1] = 0;
        c.begin();
        pc.mode = 1; pc.cur = 0;
        c.dispatch(pc, n);
        c.submit();
        uint32_t cur = 0, count = ctr->count[0];
        uint64_t depth = 1;
        while (count) {
            ctr->count[1 - cur] = 0;
            c.begin();
            pc.mode = 2; pc.cur = cur; pc.cur_count = count;
            c.dispatch(pc, count);
            c.submit();
            cur = 1 - cur;
            count = ctr->count[cur];
            if (++depth > (uint64_t)n + 1) throw std::runtime_error("vulkan push-relabel: BFS deeper than n");
        }
        c.begin();
        pc.mode = 3;
        c.dispatch(pc, n);
        c.submit();
        check("global relabel");
        ++st.global_relabels;
    };
    auto build_active = [&]() -> uint32_t {
        ctr->count[0] = 0;
        c.begin();
        pc.mode = 4; pc.cur = 0;
        c.dispatch(pc, n);
        c.submit();
        return ctr->count[0];
    };

    const auto t1 = std::chrono::steady_clock::now();
    c.begin();
    pc.mode = 0;
    c.dispatch(pc, n);
    c.submit();
    global_relabel();
    uint32_t cur = 0, count = build_active();
    const uint64_t period = st.relabel_period > 0 ? std::max<uint64_t>(1, (st.relabel_period + steps - 1) / steps) : 0;
    while (count) {
        ctr->count[1 - cur] = 0;
        c.begin();
        pc.mode = 5; pc.cur = cur; pc.cur_count = count;
        c.dispatch(pc, count);
        c.submit();
        ++st.rounds;
        cur = 1 - cur;
        count = ctr->count[cur];
        if (period && count && st.rounds % period == 0) {
            global_relabel();
            count = build_active();
            cur = 0;
        }
        if ((st.rounds & 255) == 0) check("discharge");
    }
    check("solve");
    global_relabel();
    c.begin();
    pc.mode = 6;
    c.dispatch(pc, n);
    c.submit();
    st.solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    Buf down = c.make(4ull * n, true);
    c.copy(b[B_QD], down, 4ull * n);
    const uint32_t* part = static_cast<const uint32_t*>(down.map);
    outside.resize(n);
    for (uint32_t i = 0; i < n; ++i) outside[i] = (uint8_t)part[i];
    flow = (int64_t)ctr->flow;
    return true;
}

}  // namespace wtivo
