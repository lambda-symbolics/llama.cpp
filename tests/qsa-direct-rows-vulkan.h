// Standalone correctness fixture. No backend or graph integration.
#pragma once

#include "ggml.h"

#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace qsa_vk {
template<class T> T info(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

inline void check(VkResult result) {
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "Vulkan fixture failed: VkResult=%d\n", int(result));
        std::abort();
    }
}

inline std::vector<int32_t> rows(const char * shader_path, uint32_t device_index,
        uint32_t kv, uint32_t n_pick, uint32_t n_top, uint32_t n_rows, uint32_t cap,
        const std::vector<int32_t> & top, const std::vector<float> & score,
        const std::vector<int32_t> & pools, const std::vector<int32_t> & tails) {
    std::ifstream file(shader_path, std::ios::binary | std::ios::ate);
    GGML_ASSERT(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
    std::vector<uint32_t> code(size_t(file.tellg()) / 4);
    file.seekg(0);
    GGML_ASSERT(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));

    auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "qsa-direct-rows-oracle";
    app.apiVersion = VK_API_VERSION_1_3;
    auto ici = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    VkInstance instance;
    check(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t device_count = 0;
    check(vkEnumeratePhysicalDevices(instance, &device_count, nullptr));
    GGML_ASSERT(device_index < device_count);
    std::vector<VkPhysicalDevice> devices(device_count);
    check(vkEnumeratePhysicalDevices(instance, &device_count, devices.data()));
    const VkPhysicalDevice physical = devices[device_index];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    GGML_ASSERT(props.apiVersion >= VK_API_VERSION_1_3);
    GGML_ASSERT(props.limits.maxComputeSharedMemorySize >= 4 * ((kv + 31) / 32 + 256));
    GGML_ASSERT(props.limits.maxComputeWorkGroupInvocations >= 256 && props.limits.maxComputeWorkGroupSize[0] >= 256);
    std::printf("Vulkan device %u: %s, KV=%u, capacity=%u\n", device_index, props.deviceName, kv, cap);
    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
    uint32_t family = 0;
    while (family < family_count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) { ++family; }
    GGML_ASSERT(family < family_count);
    const float priority = 1.0f;
    auto qci = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    auto dci = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    check(vkCreateDevice(physical, &dci, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);

    struct buffer { VkBuffer handle{}; VkDeviceMemory memory{}; void * data{}; };
    std::array<buffer, 5> buffers{};
    const size_t output_bytes = size_t(n_rows) * cap * sizeof(int32_t);
    const std::array<size_t, 5> sizes = {top.size() * 4, score.size() * 4, pools.size() * 4, tails.size() * 4, output_bytes + 64};
    const std::array<const void *, 4> inputs = {top.data(), score.data(), pools.data(), tails.data()};
    VkPhysicalDeviceMemoryProperties memory_props;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    for (uint32_t b = 0; b < buffers.size(); ++b) {
        auto bci = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bci.size = sizes[b];
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bci, nullptr, &buffers[b].handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffers[b].handle, &req);
        uint32_t memory_type = UINT32_MAX;
        for (uint32_t pass = 0; pass < 2 && memory_type == UINT32_MAX; ++pass) {
            const VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                    (pass == 0 ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0);
            for (uint32_t m = 0; m < memory_props.memoryTypeCount; ++m) {
                if ((req.memoryTypeBits & (1u << m)) && (memory_props.memoryTypes[m].propertyFlags & flags) == flags) {
                    memory_type = m;
                    break;
                }
            }
        }
        GGML_ASSERT(memory_type != UINT32_MAX);
        auto mai = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memory_type;
        check(vkAllocateMemory(device, &mai, nullptr, &buffers[b].memory));
        check(vkBindBufferMemory(device, buffers[b].handle, buffers[b].memory, 0));
        check(vkMapMemory(device, buffers[b].memory, 0, VK_WHOLE_SIZE, 0, &buffers[b].data));
        if (b < 4) { std::memcpy(buffers[b].data, inputs[b], sizes[b]); }
        else { std::memset(buffers[b].data, 0xCD, sizes[b]); }
    }

    std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
    for (uint32_t b = 0; b < bindings.size(); ++b) {
        bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    auto slci = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    slci.bindingCount = uint32_t(bindings.size());
    slci.pBindings = bindings.data();
    VkDescriptorSetLayout set_layout;
    check(vkCreateDescriptorSetLayout(device, &slci, nullptr, &set_layout));
    const VkPushConstantRange push_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 5 * sizeof(uint32_t)};
    auto plci = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plci.setLayoutCount = 1; plci.pSetLayouts = &set_layout;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &push_range;
    VkPipelineLayout layout;
    check(vkCreatePipelineLayout(device, &plci, nullptr, &layout));
    auto smci = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    smci.codeSize = code.size() * 4; smci.pCode = code.data();
    VkShaderModule shader;
    check(vkCreateShaderModule(device, &smci, nullptr, &shader));
    const VkSpecializationMapEntry entry{0, 0, sizeof(kv)};
    const VkSpecializationInfo spec{1, &entry, sizeof(kv), &kv};
    auto pci = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    pci.stage = info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = shader;
    pci.stage.pName = "main"; pci.stage.pSpecializationInfo = &spec;
    pci.layout = layout;
    VkPipeline pipeline;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline));
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    auto dpci = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &pool_size;
    VkDescriptorPool pool;
    check(vkCreateDescriptorPool(device, &dpci, nullptr, &pool));
    auto dsai = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    dsai.descriptorPool = pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &set_layout;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(device, &dsai, &set));
    std::array<VkDescriptorBufferInfo, 5> buffer_info{};
    std::array<VkWriteDescriptorSet, 5> writes{};
    for (uint32_t b = 0; b < buffers.size(); ++b) {
        buffer_info[b] = {buffers[b].handle, 0, sizes[b]};
        writes[b] = info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        writes[b].dstSet = set; writes[b].dstBinding = b;
        writes[b].descriptorCount = 1; writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo = &buffer_info[b];
    }
    vkUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    auto cpci = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpci.queueFamilyIndex = family;
    VkCommandPool command_pool;
    check(vkCreateCommandPool(device, &cpci, nullptr, &command_pool));
    auto cbai = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cbai.commandPool = command_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer command;
    check(vkAllocateCommandBuffers(device, &cbai, &command));
    auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    check(vkBeginCommandBuffer(command, &begin));
    auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    const std::array<uint32_t, 5> push{n_top, n_pick, cap, n_rows, 1};
    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push.data());
    vkCmdDispatch(command, n_rows, 1, 1);
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(command));
    auto fci = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    VkFence fence;
    check(vkCreateFence(device, &fci, nullptr, &fence));
    auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount = 1; submit.pCommandBuffers = &command;
    check(vkQueueSubmit(queue, 1, &submit, fence));
    check(vkWaitForFences(device, 1, &fence, VK_TRUE, 60000000000ull));
    std::vector<int32_t> output(size_t(n_rows) * cap);
    if (output_bytes) { std::memcpy(output.data(), buffers[4].data, output_bytes); }
    const auto * bytes = static_cast<const uint8_t *>(buffers[4].data);
    for (size_t b = output_bytes; b < sizes[4]; ++b) { GGML_ASSERT(bytes[b] == 0xCD); }

    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    for (auto & b : buffers) {
        vkUnmapMemory(device, b.memory);
        vkDestroyBuffer(device, b.handle, nullptr);
        vkFreeMemory(device, b.memory, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return output;
}
} // namespace qsa_vk
