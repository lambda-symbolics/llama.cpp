// Model-free timing only. Run the separate crafted-input oracle before this fixture.
#include "qsa-direct-rows-vulkan.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <string>

namespace {
using qsa_vk::check;
using qsa_vk::info;
constexpr uint32_t rows = 512, picks = 512, capacity = 2051;
constexpr uint32_t warmups = 4, samples = 21;

std::vector<uint32_t> read_shader(const char * path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    GGML_ASSERT(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
    std::vector<uint32_t> code(size_t(file.tellg()) / 4);
    file.seekg(0);
    GGML_ASSERT(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));
    return code;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void run(uint32_t kv, uint32_t device_index, const std::array<const char *, 3> & paths) {
    const uint32_t n_pick = kv / 4;
    auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "qsa-direct-rows-timing"; app.apiVersion = VK_API_VERSION_1_3;
    auto ici = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    VkInstance instance;
    check(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t n_devices = 0;
    check(vkEnumeratePhysicalDevices(instance, &n_devices, nullptr));
    GGML_ASSERT(device_index < n_devices);
    std::vector<VkPhysicalDevice> devices(n_devices);
    check(vkEnumeratePhysicalDevices(instance, &n_devices, devices.data()));
    const auto physical = devices[device_index];
    auto subgroup = info<VkPhysicalDeviceSubgroupProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    auto control = info<VkPhysicalDeviceSubgroupSizeControlProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES);
    auto properties = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    properties.pNext = &subgroup; subgroup.pNext = &control;
    vkGetPhysicalDeviceProperties2(physical, &properties);
    const auto & limits = properties.properties.limits;
    GGML_ASSERT(properties.properties.apiVersion >= VK_API_VERSION_1_3);
    GGML_ASSERT(limits.maxComputeSharedMemorySize >= 4 * ((kv + 31) / 32 + 256));
    GGML_ASSERT(limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256);
    GGML_ASSERT(limits.maxPerStageDescriptorStorageBuffers >= 6);
    GGML_ASSERT((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT));
    const uint32_t top_wg = std::min({256u, limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]});
    const uint32_t compact_max = std::min({1024u, limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]});
    const uint32_t compact_wg = std::max(subgroup.subgroupSize, compact_max / subgroup.subgroupSize * subgroup.subgroupSize);
    const uint32_t num_subgroups = compact_wg / subgroup.subgroupSize;
    GGML_ASSERT(control.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    GGML_ASSERT(num_subgroups <= control.maxComputeWorkgroupSubgroups);
    auto storage = info<VkPhysicalDevice16BitStorageFeatures>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES);
    auto features13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto features = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &storage; storage.pNext = &features13;
    vkGetPhysicalDeviceFeatures2(physical, &features);
    GGML_ASSERT(storage.storageBuffer16BitAccess && features13.subgroupSizeControl && features13.computeFullSubgroups);
    // Enable only the features needed by these shaders and the deployed compact stage.
    storage = info<VkPhysicalDevice16BitStorageFeatures>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES);
    features13 = info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    storage.storageBuffer16BitAccess = VK_TRUE; storage.pNext = &features13;
    features13.subgroupSizeControl = VK_TRUE; features13.computeFullSubgroups = VK_TRUE;
    uint32_t n_families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n_families, nullptr);
    std::vector<VkQueueFamilyProperties> families(n_families);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n_families, families.data());
    uint32_t family = 0;
    while (family < n_families && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) { ++family; }
    GGML_ASSERT(family < n_families && families[family].timestampValidBits != 0);
    const uint32_t timestamp_bits = families[family].timestampValidBits;
    const uint64_t timestamp_mask = timestamp_bits == 64 ? UINT64_MAX : (uint64_t(1) << timestamp_bits) - 1;
    const float priority = 1.0f;
    auto qci = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
    auto dci = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.pNext = &storage; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice device;
    check(vkCreateDevice(physical, &dci, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    std::printf("device=%s KV=%u rows=%u top_wg=%u compact_wg=%u subgroup=%u timestamp_bits=%u period_ns=%.3f\n",
            properties.properties.deviceName, kv, rows, top_wg, compact_wg, subgroup.subgroupSize, timestamp_bits, limits.timestampPeriod);

    // Fixed finite inputs for timing. No duplicate pools, and no score sorting in the measured interval.
    std::vector<int32_t> top(rows * picks), pools(n_pick * 4), tails(rows * 3);
    std::vector<float> scores(size_t(rows) * n_pick, 1.0f);
    std::vector<uint16_t> keep(kv, 0);
    std::vector<int32_t> expected(size_t(rows) * capacity);
    std::iota(pools.begin(), pools.end(), 0);
    std::mt19937 rng(0x515341);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t start = rng() % (n_pick - 1);
        uint32_t step = (rng() % (n_pick - 1)) | 1u;
        while (std::gcd(step, n_pick - 1) != 1) { step += 2; }
        for (uint32_t j = 0; j < picks; ++j) {
            const uint32_t pick = (start + j * step) % (n_pick - 1);
            top[r * picks + j] = int32_t(pick);
            for (uint32_t k = 0; k < 4; ++k) { expected[r * capacity + 4 * j + k] = int32_t(4 * pick + k); }
        }
        for (uint32_t k = 0; k < 3; ++k) {
            tails[r * 3 + k] = int32_t(kv - 3 + k);
            expected[r * capacity + 2048 + k] = tails[r * 3 + k];
        }
        std::sort(expected.begin() + r * capacity, expected.begin() + (r + 1) * capacity);
    }
    enum { KEEP, TOP, SCORE, POOLS, TAILS, MASK, DIRECT, LEGACY, N_BUFFERS };
    struct buffer { VkBuffer handle{}; VkDeviceMemory memory{}; void * data{}; };
    std::array<buffer, N_BUFFERS> buffers{};
    const size_t output_bytes = expected.size() * 4;
    const std::array<size_t, N_BUFFERS> sizes{keep.size() * 2, top.size() * 4, scores.size() * 4,
            pools.size() * 4, tails.size() * 4, size_t(rows) * kv * 2, output_bytes + 64, output_bytes + 64};
    const std::array<const void *, 5> inputs{keep.data(), top.data(), scores.data(), pools.data(), tails.data()};
    VkPhysicalDeviceMemoryProperties memory_props;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    for (uint32_t b = 0; b < N_BUFFERS; ++b) {
        GGML_ASSERT(sizes[b] <= limits.maxStorageBufferRange);
        auto bci = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bci.size = sizes[b]; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bci, nullptr, &buffers[b].handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffers[b].handle, &req);
        uint32_t memory_type = UINT32_MAX;
        for (uint32_t pass = 0; pass < 2 && memory_type == UINT32_MAX; ++pass) {
            const VkMemoryPropertyFlags flags = b == MASK ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT :
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                    (pass == 0 ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0);
            for (uint32_t m = 0; m < memory_props.memoryTypeCount; ++m) {
                const auto properties = memory_props.memoryTypes[m].propertyFlags;
                if (b == MASK && pass == 0 && (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { continue; }
                if ((req.memoryTypeBits & (1u << m)) && (properties & flags) == flags) {
                    memory_type = m; break;
                }
            }
        }
        GGML_ASSERT(memory_type != UINT32_MAX);
        auto mai = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        mai.allocationSize = req.size; mai.memoryTypeIndex = memory_type;
        check(vkAllocateMemory(device, &mai, nullptr, &buffers[b].memory));
        check(vkBindBufferMemory(device, buffers[b].handle, buffers[b].memory, 0));
        if (b != MASK) {
            check(vkMapMemory(device, buffers[b].memory, 0, VK_WHOLE_SIZE, 0, &buffers[b].data));
            if (b < inputs.size()) { std::memcpy(buffers[b].data, inputs[b], sizes[b]); }
            else { std::memset(buffers[b].data, 0xCD, sizes[b]); }
        }
        const auto flags = memory_props.memoryTypes[memory_type].propertyFlags;
        std::printf("  buffer=%u bytes=%zu device_local=%u\n", b, sizes[b], unsigned(bool(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));
    }

    struct stage { VkDescriptorSetLayout set_layout{}; VkPipelineLayout layout{}; VkPipeline pipeline{}; VkDescriptorSet set{}; };
    std::array<stage, 3> stages{}; // direct, TOP_K_MASK, compact
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 13};
    auto dpci = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpci.maxSets = 3; dpci.poolSizeCount = 1; dpci.pPoolSizes = &pool_size;
    VkDescriptorPool descriptor_pool;
    check(vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool));
    auto make_stage = [&](uint32_t s, const std::vector<uint32_t> & binding_buffers,
            uint32_t push_size, const std::vector<uint32_t> & constants) {
        auto & stage = stages[s];
        std::vector<VkDescriptorSetLayoutBinding> bindings(binding_buffers.size());
        for (uint32_t b = 0; b < bindings.size(); ++b) { bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; }
        auto slci = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        slci.bindingCount = uint32_t(bindings.size()); slci.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &slci, nullptr, &stage.set_layout));
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
        auto plci = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        plci.setLayoutCount = 1; plci.pSetLayouts = &stage.set_layout; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &plci, nullptr, &stage.layout));
        const auto code = read_shader(paths[s]);
        auto smci = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        smci.codeSize = code.size() * 4; smci.pCode = code.data();
        VkShaderModule shader;
        check(vkCreateShaderModule(device, &smci, nullptr, &shader));
        std::vector<VkSpecializationMapEntry> entries(constants.size());
        for (uint32_t c = 0; c < entries.size(); ++c) { entries[c] = {c, c * 4, 4}; }
        const VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), constants.size() * 4, constants.data()};
        auto required = info<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
        required.requiredSubgroupSize = subgroup.subgroupSize;
        auto pci = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pci.stage = info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = shader; pci.stage.pName = "main"; pci.stage.pSpecializationInfo = &spec;
        if (s == 2) { pci.stage.pNext = &required; pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT; }
        pci.layout = stage.layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &stage.pipeline));
        vkDestroyShaderModule(device, shader, nullptr);
        auto dsai = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        dsai.descriptorPool = descriptor_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &stage.set_layout;
        check(vkAllocateDescriptorSets(device, &dsai, &stage.set));
        std::vector<VkDescriptorBufferInfo> infos(binding_buffers.size());
        std::vector<VkWriteDescriptorSet> writes(binding_buffers.size());
        for (uint32_t b = 0; b < binding_buffers.size(); ++b) {
            const uint32_t index = binding_buffers[b];
            infos[b] = {buffers[index].handle, 0, sizes[index]};
            writes[b] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[b].dstSet = stage.set; writes[b].dstBinding = b; writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[b].pBufferInfo = &infos[b];
        }
        vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    };
    make_stage(0, {TOP, SCORE, POOLS, TAILS, DIRECT}, 20, {kv});
    make_stage(1, {KEEP, TOP, SCORE, POOLS, TAILS, MASK}, 96, {top_wg});
    make_stage(2, {MASK, LEGACY}, 28, {compact_wg, num_subgroups});
    const std::array<uint32_t, 5> direct_push{picks, n_pick, capacity, rows, 1};
    const std::array<uint32_t, 24> top_push{kv, picks, n_pick, 4, 3, 1, 0xFC00, rows, 1,
            1, 1, 1, kv, kv, kv, kv, kv * rows, kv * rows, 0, 0, 0, 0, 0, 0};
    const std::array<uint32_t, 7> compact_push{kv, rows, 1, kv, kv * rows, kv * rows, capacity};
    auto qpci = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 5;
    VkQueryPool queries;
    check(vkCreateQueryPool(device, &qpci, nullptr, &queries));
    auto cpci = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpci.queueFamilyIndex = family;
    VkCommandPool command_pool;
    check(vkCreateCommandPool(device, &cpci, nullptr, &command_pool));
    auto cbai = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cbai.commandPool = command_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 2;
    std::array<VkCommandBuffer, 2> commands;
    check(vkAllocateCommandBuffers(device, &cbai, commands.data()));
    for (uint32_t path = 0; path < 2; ++path) {
        const auto command = commands[path];
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        check(vkBeginCommandBuffer(command, &begin));
        const uint32_t first = path == 0 ? 0 : 3, count = path == 0 ? 3 : 2;
        vkCmdResetQueryPool(command, queries, first, count);
        auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, first);
        auto dispatch = [&](uint32_t s, const void * push, uint32_t size) {
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, stages[s].pipeline);
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, stages[s].layout, 0, 1, &stages[s].set, 0, nullptr);
            vkCmdPushConstants(command, stages[s].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push);
            vkCmdDispatch(command, rows, 1, 1);
        };
        auto sync = [&]() {
            barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = barrier.srcAccessMask;
            const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            vkCmdPipelineBarrier(command, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        };
        if (path == 0) {
            dispatch(1, top_push.data(), sizeof(top_push));
            sync();
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, 1);
            dispatch(2, compact_push.data(), sizeof(compact_push));
        } else { dispatch(0, direct_push.data(), sizeof(direct_push)); }
        sync();
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, first + count - 1);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(command));
    }
    auto fci = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    VkFence fence;
    check(vkCreateFence(device, &fci, nullptr, &fence));
    auto submit = [&](uint32_t path) {
        check(vkResetFences(device, 1, &fence));
        auto si = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        si.commandBufferCount = 1; si.pCommandBuffers = &commands[path];
        check(vkQueueSubmit(queue, 1, &si, fence));
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, 60000000000ull));
    };
    auto verify = [&]() {
        for (uint32_t b : {DIRECT, LEGACY}) {
            GGML_ASSERT(std::memcmp(buffers[b].data, expected.data(), output_bytes) == 0);
            const auto * bytes = static_cast<const uint8_t *>(buffers[b].data);
            for (size_t i = output_bytes; i < sizes[b]; ++i) { GGML_ASSERT(bytes[i] == 0xCD); }
        }
    };
    for (uint32_t i = 0; i < warmups; ++i) { submit(i & 1); submit(1 - (i & 1)); }
    verify();
    std::array<std::vector<double>, 4> timings; // mask, compact, pair, direct
    for (auto & t : timings) { t.reserve(samples); }
    for (uint32_t i = 0; i < samples; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t path = (i + j) & 1;
            submit(path);
            std::array<uint64_t, 3> stamps{};
            const uint32_t first = path == 0 ? 0 : 3, count = path == 0 ? 3 : 2;
            check(vkGetQueryPoolResults(device, queries, first, count, sizeof(uint64_t) * count,
                    stamps.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            auto ms = [&](uint32_t a, uint32_t b) { return double((stamps[b] - stamps[a]) & timestamp_mask) * limits.timestampPeriod / 1e6; };
            if (path == 0) {
                timings[0].push_back(ms(0, 1)); timings[1].push_back(ms(1, 2)); timings[2].push_back(ms(0, 2));
            } else { timings[3].push_back(ms(0, 1)); }
        }
    }
    verify();
    std::printf("KV=%u rows=%u warmups=%u samples=%u median_ms mask=%.6f compact=%.6f pair=%.6f direct=%.6f pair_over_direct=%.3f bytes=OK guards=OK\n",
            kv, rows, warmups, samples, median(timings[0]), median(timings[1]), median(timings[2]), median(timings[3]), median(timings[2]) / median(timings[3]));
    vkDestroyFence(device, fence, nullptr);
    vkDestroyQueryPool(device, queries, nullptr);
    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    for (auto & s : stages) {
        vkDestroyPipeline(device, s.pipeline, nullptr); vkDestroyPipelineLayout(device, s.layout, nullptr);
        vkDestroyDescriptorSetLayout(device, s.set_layout, nullptr);
    }
    for (auto & b : buffers) {
        if (b.data) { vkUnmapMemory(device, b.memory); }
        vkDestroyBuffer(device, b.handle, nullptr); vkFreeMemory(device, b.memory, nullptr);
    }
    vkDestroyDevice(device, nullptr); vkDestroyInstance(instance, nullptr);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: %s direct.spv top_k_mask_f16.spv compact_subgroup.spv [device_index]\n", argv[0]);
        return 2;
    }
    uint32_t device_index = 0;
    if (argc == 5) {
        char * end = nullptr;
        const unsigned long index = std::strtoul(argv[4], &end, 10);
        GGML_ASSERT(end != argv[4] && *end == '\0' && index <= UINT32_MAX);
        device_index = uint32_t(index);
    }
    const std::array<const char *, 3> paths{argv[1], argv[2], argv[3]};
    for (uint32_t kv : {32768u, 131072u, 176128u}) { run(kv, device_index, paths); }
}
