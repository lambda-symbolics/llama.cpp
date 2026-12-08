#include "ggml.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

template <class T> T info(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

void check(VkResult result) {
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "Vulkan error: %d\n", int(result));
        std::abort();
    }
}

struct block {
    ggml_fp16_t scale;
    int8_t qs[32];
};
static_assert(sizeof(block) == 34);

constexpr uint32_t dim = 128;
constexpr uint32_t heads = 4;
constexpr uint32_t half_row = 4;

struct fixture {
    uint32_t keys;
    uint32_t cells;
    uint32_t stride;
    std::vector<block> cache;
    std::vector<block> packed;
    std::vector<uint32_t> reps;
    std::vector<ggml_fp16_t> mask;
    std::vector<float> expected;
    std::array<float, dim * heads> query;
    std::array<float, heads> weights{0.125f, 0.25f, 0.375f, 0.5f};

    fixture(uint32_t n, bool shuffled) : keys(n), cells(4 * n + 4), stride(shuffled ? 9 : 8),
            cache(cells * stride), packed(n * half_row), reps(n), mask(n), expected(n) {
        std::mt19937 rng(3928701);
        for (auto & b : cache) {
            b.scale = ggml_fp32_to_fp16(float(1 + rng() % 77) / 1024.0f);
            for (auto & q : b.qs) {
                q = int(rng() % 255) - 127;
            }
        }
        for (auto & q : query) {
            q = float(int(rng() % 257) - 128) / 256.0f;
        }
        for (uint32_t i = 0; i < keys; ++i) {
            reps[i] = 4 * i + 3;
        }
        if (shuffled) {
            std::shuffle(reps.begin(), reps.end(), rng);
            reps[1] = reps[0];
            mask[3] = 0xfc00;
        }
        reps.back() = cells - 1;
        mask.back() = 0xfc00;
        for (uint32_t i = 0; i < keys; ++i) {
            std::copy_n(cache.data() + reps[i] * stride + half_row, half_row, packed.data() + i * half_row);
            if (mask[i] == 0xfc00) {
                expected[i] = -INFINITY;
                continue;
            }
            for (uint32_t h = 0; h < heads; ++h) {
                float dot = 0;
                for (uint32_t d = 0; d < dim; ++d) {
                    const auto & b = cache[reps[i] * stride + half_row + d / 32];
                    const float k = ggml_fp16_to_fp32(b.scale) * b.qs[d % 32];
                    dot += query[h * dim + d] * k;
                }
                expected[i] += weights[h] * std::max(dot, 0.0f);
            }
        }
    }
};

struct buffer {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
    VkDeviceSize span;
    void * mapped;
};
struct stage {
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    std::vector<VkDescriptorSet> sets;
};

void run(const fixture & f, const std::array<const char *, 3> & paths, uint32_t layers, bool timing) {
    auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.apiVersion = VK_API_VERSION_1_3;
    auto ici = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    VkInstance instance;
    check(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    GGML_ASSERT(count == 1);
    VkPhysicalDevice physical;
    check(vkEnumeratePhysicalDevices(instance, &count, &physical));
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    GGML_ASSERT(props.vendorID == 0x1002 && props.deviceID == 0x747e);
    GGML_ASSERT(props.apiVersion >= VK_API_VERSION_1_3 && props.limits.maxComputeWorkGroupInvocations >= 512);

    auto f11 = info<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    auto f12 = info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    auto f13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto features = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(physical, &features);
    GGML_ASSERT(f11.storageBuffer16BitAccess && f12.storageBuffer8BitAccess && f12.shaderFloat16 && f12.shaderInt8 && f13.maintenance4);
    f11 = info<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    f12 = info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    f13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    f11.pNext = &f12;
    f12.pNext = &f13;
    f11.storageBuffer16BitAccess = VK_TRUE;
    f12.storageBuffer8BitAccess = f12.shaderFloat16 = f12.shaderInt8 = VK_TRUE;
    f13.maintenance4 = VK_TRUE;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    const auto it = std::find_if(families.begin(), families.end(), [](const auto & p) {
        return (p.queueFlags & VK_QUEUE_COMPUTE_BIT) && p.timestampValidBits;
    });
    GGML_ASSERT(it != families.end());
    const uint32_t family = uint32_t(it - families.begin());
    const uint32_t bits = it->timestampValidBits;
    const uint64_t ticks_mask = bits == 64 ? UINT64_MAX : (uint64_t(1) << bits) - 1;
    const float priority = 1.0f;
    auto qci = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    auto dci = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.pNext = &f11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    check(vkCreateDevice(physical, &dci, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);

    enum { CACHE, PACKED, REPS, QUERY, WEIGHTS, MASK, GATHERED, BASE, DIRECT, COMPACT, N_BUFFERS };
    enum { GATHER, BT1, STRIDED_BT1, PACKED_BT1, N_STAGES };
    const auto copies = [layers](uint32_t i) {
        return i == CACHE || i == PACKED || i == DIRECT || i == COMPACT ? layers : 1;
    };
    const size_t out_bytes = f.keys * sizeof(float);
    const size_t gathered_bytes = f.keys * dim * sizeof(float);
    std::array<buffer, N_BUFFERS> buffers{};
    const std::array<size_t, N_BUFFERS> sizes{f.cache.size() * sizeof(block), f.packed.size() * sizeof(block),
        f.keys * sizeof(uint32_t), sizeof(f.query), sizeof(f.weights), f.keys * sizeof(ggml_fp16_t),
        gathered_bytes + 64, out_bytes + 64, out_bytes + 64, out_bytes + 64};
    const std::array<const void *, 6> inputs{f.cache.data(), f.packed.data(), f.reps.data(), f.query.data(), f.weights.data(), f.mask.data()};
    const VkDeviceSize align = props.limits.minStorageBufferOffsetAlignment;
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < N_BUFFERS; ++i) {
        auto & b = buffers[i];
        b.size = sizes[i];
        b.span = (b.size + align - 1) / align * align;
        GGML_ASSERT(b.size <= props.limits.maxStorageBufferRange);
        auto bci = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bci.size = b.span * copies(i);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &bci, nullptr, &b.handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.handle, &req);
        const auto need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t m = 0;
        while (m < memory.memoryTypeCount && (!(req.memoryTypeBits & (1u << m)) || (memory.memoryTypes[m].propertyFlags & need) != need)) {
            ++m;
        }
        GGML_ASSERT(m < memory.memoryTypeCount);
        auto mai = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        mai.memoryTypeIndex = m;
        mai.allocationSize = req.size;
        check(vkAllocateMemory(device, &mai, nullptr, &b.memory));
        check(vkBindBufferMemory(device, b.handle, b.memory, 0));
        check(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        for (uint32_t layer = 0; layer < copies(i); ++layer) {
            auto * data = static_cast<uint8_t *>(b.mapped) + b.span * layer;
            if (i < inputs.size()) {
                std::memcpy(data, inputs[i], b.size);
            } else {
                std::memset(data, 0xcd, b.size);
            }
        }
    }

    std::array<stage, N_STAGES> stages{};
    const VkDescriptorPoolSize descriptors{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 + 11 * layers};
    auto dpci = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpci.maxSets = 2 + 2 * layers;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &descriptors;
    VkDescriptorPool pool;
    check(vkCreateDescriptorPool(device, &dpci, nullptr, &pool));
    auto make = [&](uint32_t id, const char * path, const std::vector<uint32_t> & bind, uint32_t push_size,
                    const std::array<uint32_t, 2> * constants, uint32_t sets) {
        auto & s = stages[id];
        s.sets.resize(sets);
        std::vector<VkDescriptorSetLayoutBinding> layout(bind.size());
        for (uint32_t i = 0; i < bind.size(); ++i) {
            layout[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto slci = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        slci.bindingCount = uint32_t(layout.size());
        slci.pBindings = layout.data();
        check(vkCreateDescriptorSetLayout(device, &slci, nullptr, &s.set_layout));
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
        auto plci = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &s.set_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &plci, nullptr, &s.layout));
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        GGML_ASSERT(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
        std::vector<uint32_t> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        GGML_ASSERT(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));
        auto smci = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule shader;
        check(vkCreateShaderModule(device, &smci, nullptr, &shader));
        const VkSpecializationMapEntry entries[]{{0, 0, 4}, {1, 4, 4}};
        const VkSpecializationInfo spec{2, entries, 8, constants ? constants->data() : nullptr};
        auto pci = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pci.stage = info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = shader;
        pci.stage.pName = "main";
        pci.stage.pSpecializationInfo = constants ? &spec : nullptr;
        pci.layout = s.layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &s.pipeline));
        vkDestroyShaderModule(device, shader, nullptr);
        std::vector<VkDescriptorBufferInfo> infos(bind.size());
        std::vector<VkWriteDescriptorSet> writes(bind.size());
        for (uint32_t layer = 0; layer < sets; ++layer) {
            auto dsai = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
            dsai.descriptorPool = pool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &s.set_layout;
            check(vkAllocateDescriptorSets(device, &dsai, &s.sets[layer]));
            for (uint32_t i = 0; i < bind.size(); ++i) {
                const auto & b = buffers[bind[i]];
                infos[i] = {b.handle, b.span * (copies(bind[i]) == 1 ? 0 : layer), b.size};
                writes[i] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
                writes[i].dstSet = s.sets[layer];
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &infos[i];
            }
            vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
        }
    };

    const uint32_t n = f.keys;
    const uint32_t row_bytes = f.stride * sizeof(block);
    const uint32_t f32_row = dim * sizeof(float);
    const std::array<uint32_t, 29> gather_push{
        dim * n, dim, f.cells, 1, 1, 1, f.stride, f.stride * f.cells, f.stride * f.cells,
        n, 1, 1, 1, 1, n, n, n, dim, n, 1, 1, 1, dim, dim*n, dim*n, half_row << 16, 0, 0, 0};
    const std::array<uint32_t, 15> bt1_push{
        n, heads, 1, 1, dim, dim*heads, dim*heads, f32_row, f32_row*n, heads, heads, n, n, n, n};
    const std::array<uint32_t, 16> direct_push{
        n, heads, 1, 1, dim, dim*heads, dim*heads, row_bytes, 0, heads, heads, n, n, n, n, half_row * sizeof(block)};
    const std::array<uint32_t, 2> f32_spec{GGML_TYPE_F32, 16}, q8_spec{GGML_TYPE_Q8_0, sizeof(block)};
    auto compact_push = bt1_push;
    compact_push[7] = half_row * sizeof(block);
    compact_push[8] = compact_push[7] * n;
    make(GATHER, paths[0], {CACHE, REPS, GATHERED}, sizeof(gather_push), nullptr, 1);
    make(BT1, paths[1], {QUERY, GATHERED, WEIGHTS, MASK, BASE}, sizeof(bt1_push), &f32_spec, 1);
    make(STRIDED_BT1, paths[2], {QUERY, CACHE, WEIGHTS, MASK, DIRECT, REPS}, sizeof(direct_push), &q8_spec, layers);
    make(PACKED_BT1, paths[1], {QUERY, PACKED, WEIGHTS, MASK, COMPACT}, sizeof(compact_push), &q8_spec, layers);

    auto qpci = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool queries;
    check(vkCreateQueryPool(device, &qpci, nullptr, &queries));
    auto cpci = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpci.queueFamilyIndex = family;
    VkCommandPool commands;
    check(vkCreateCommandPool(device, &cpci, nullptr, &commands));
    auto cbai = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cbai.commandPool = commands;
    std::array<VkCommandBuffer, 3> cb;
    cbai.commandBufferCount = cb.size();
    check(vkAllocateCommandBuffers(device, &cbai, cb.data()));
    for (uint32_t arm = 0; arm < cb.size(); ++arm) {
        const auto cmd = cb[arm];
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        check(vkBeginCommandBuffer(cmd, &begin));
        vkCmdResetQueryPool(cmd, queries, 0, 2);
        auto sync = [&](VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags src_access, VkAccessFlags dst_access) {
            auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
            barrier.srcAccessMask = src_access;
            barrier.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        };
        const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        sync(VK_PIPELINE_STAGE_HOST_BIT, compute, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
        auto dispatch = [&](uint32_t s, uint32_t layer, const auto & push, uint32_t x, uint32_t y) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stages[s].pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stages[s].layout, 0, 1, &stages[s].sets[layer], 0, nullptr);
            vkCmdPushConstants(cmd, stages[s].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push.data());
            vkCmdDispatch(cmd, x, y, 1);
        };
        if (arm == 0) {
            dispatch(GATHER, 0, gather_push, 1, n);
            sync(compute, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            dispatch(BT1, 0, bt1_push, (n + 63) / 64, 1);
        } else {
            for (uint32_t layer = 0; layer < layers; ++layer) {
                if (layer != 0) {
                    sync(compute, compute, 0, 0);
                }
                if (arm == 1) {
                    dispatch(STRIDED_BT1, layer, direct_push, (n + 63) / 64, 1);
                } else {
                    dispatch(PACKED_BT1, layer, compact_push, (n + 63) / 64, 1);
                }
            }
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
        sync(compute, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        check(vkEndCommandBuffer(cmd));
    }

    auto fci = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    VkFence fence;
    check(vkCreateFence(device, &fci, nullptr, &fence));
    auto submit = [&](uint32_t arm) {
        check(vkResetFences(device, 1, &fence));
        auto si = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb[arm];
        check(vkQueueSubmit(queue, 1, &si, fence));
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, 60'000'000'000ull));
        std::array<uint64_t, 2> t{};
        check(vkGetQueryPoolResults(device, queries, 0, t.size(), sizeof(t), t.data(), 8, VK_QUERY_RESULT_64_BIT));
        return double((t[1] - t[0]) & ticks_mask) * props.limits.timestampPeriod / 1000.0;
    };
    auto top = [&](const float * scores, uint32_t k) {
        std::vector<uint32_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        indices.resize(k);
        std::sort(indices.begin(), indices.end());
        return indices;
    };
    auto verify = [&]() {
        const auto * a = static_cast<const float *>(buffers[BASE].mapped);
        const uint32_t k = std::min<uint32_t>(512, n / 2);
        double err2 = 0, norm2 = 0;
        float max_err = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (f.mask[i] == 0xfc00) {
                GGML_ASSERT(a[i] == -INFINITY);
            } else {
                GGML_ASSERT(std::isfinite(a[i]));
                const float err = a[i] - f.expected[i];
                max_err = std::max(max_err, std::fabs(err));
                err2 += double(err) * err;
                norm2 += double(f.expected[i]) * f.expected[i];
            }
        }
        GGML_ASSERT(norm2 > 0 && err2 / norm2 < 1e-6);
        const auto oracle = top(f.expected.data(), k);
        const auto baseline = top(a, k);
        const auto cutoff_index = *std::min_element(oracle.begin(), oracle.end(), [&](uint32_t x, uint32_t y) {
            return f.expected[x] < f.expected[y];
        });
        uint32_t boundary_differences = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (std::binary_search(oracle.begin(), oracle.end(), i) != std::binary_search(baseline.begin(), baseline.end(), i)) {
                GGML_ASSERT(std::fabs(f.expected[i] - f.expected[cutoff_index]) <= 2 * max_err);
                ++boundary_differences;
            }
        }
        for (uint32_t index : {BASE, DIRECT, COMPACT, GATHERED}) {
            const auto & buf = buffers[index];
            for (uint32_t layer = 0; layer < copies(index); ++layer) {
                const auto * bytes = static_cast<const uint8_t *>(buf.mapped) + layer * buf.span;
                GGML_ASSERT(std::all_of(bytes + buf.size - 64, bytes + buf.size, [](uint8_t v) { return v == 0xcd; }));
                if (index == DIRECT || index == COMPACT) {
                    GGML_ASSERT(std::memcmp(a, bytes, out_bytes) == 0);
                    GGML_ASSERT(top(reinterpret_cast<const float *>(bytes), k) == baseline);
                }
            }
        }
        return std::pair{err2 / norm2, boundary_differences};
    };
    submit(0);
    submit(1);
    submit(2);
    const auto [nmse, differences] = verify();
    if (timing) {
        std::array<std::vector<double>, 2> samples;
        for (uint32_t i = 0; i < 35; ++i) {
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t arm = (i + j) % 2;
                const double us = submit(arm + 1) / layers;
                if (i >= 4) {
                    samples[arm].push_back(us);
                }
            }
        }
        verify();
        for (auto & v : samples) {
            std::sort(v.begin(), v.end());
        }
        std::printf("layers=%u keys=%u stride_bytes=%u plane_bytes=%zu strided_us=%.3f packed_us=%.3f samples=31\n",
            layers, n, row_bytes, layers * f.packed.size() * sizeof(block), samples[0][15], samples[1][15]);
    }
    std::printf("layers=%u keys=%u matched GPU scores, indices and guards, CPU NMSE=%.3g CPU boundary differences=%u\n",
        layers, n, nmse, differences);
    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyQueryPool(device, queries, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    for (auto & s : stages) {
        vkDestroyPipeline(device, s.pipeline, nullptr);
        vkDestroyPipelineLayout(device, s.layout, nullptr);
        vkDestroyDescriptorSetLayout(device, s.set_layout, nullptr);
    }
    for (auto & b : buffers) {
        vkUnmapMemory(device, b.memory);
        vkDestroyBuffer(device, b.handle, nullptr);
        vkFreeMemory(device, b.memory, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s gather.spv bt1.spv direct.spv\n", argv[0]);
        return 2;
    }
    for (uint32_t n : {63, 64, 65, 43009}) {
        run(fixture(n, true), {argv[1], argv[2], argv[3]}, 1, false);
    }
    const fixture full(43008, false);
    run(full, {argv[1], argv[2], argv[3]}, 1, true);
    run(full, {argv[1], argv[2], argv[3]}, 16, true);
}
