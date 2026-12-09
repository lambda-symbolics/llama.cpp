#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace {

void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void check(VkResult result) {
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "Vulkan result: %d\n", int(result));
        std::exit(1);
    }
}

VkShaderModule shader(VkDevice device, const char * path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = in.tellg();
    require(size > 0 && size <= 1 << 20 && size % 4 == 0, "Invalid shader size");
    std::vector<uint32_t> words(size / 4);
    require(bool(in.seekg(0).read(reinterpret_cast<char *>(words.data()), size)), "Could not read shader");
    const VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, size_t(size), words.data()};
    VkShaderModule result;
    check(vkCreateShaderModule(device, &info, nullptr, &result));
    return result;
}

struct activation {
    uint32_t width;
    float gate_in = 0.25f;
    float gate_out = 4.0f;
    float up_in = 0.04f;
    float up_out = 25.0f;
    float offset = 0.0f;
};

struct quantization {
    uint32_t ne;
    uint32_t blocks;
};

struct fused_quantization {
    quantization quantize;
    activation situ;
};

static_assert(sizeof(activation) == 24 && sizeof(fused_quantization) == 32);

} // namespace

int main(int argc, char ** argv) {
    require(argc == 6, "usage: test-situ-q8-bytes SITU Q8_1 FUSED SUBGROUP ROWS");
    const uint32_t subgroup = uint32_t(std::strtoul(argv[4], nullptr, 10));
    const uint32_t rows = uint32_t(std::strtoul(argv[5], nullptr, 10));
    require((subgroup == 32 || subgroup == 64) && (rows == 257 || rows == 8192), "Invalid fixture shape");
    constexpr uint32_t width = 1152;
    const uint32_t ne = width * rows;
    const size_t quant_bytes = ne / 128 * 144;
    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SiTU Q8_1 fixture", 1, nullptr, 0, VK_API_VERSION_1_3};
    const VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance instance;
    check(vkCreateInstance(&instance_info, nullptr, &instance));
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    for (auto dev : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        if (props.vendorID == 0x1002 && props.deviceID == 0x747e) {
            require(!gpu && props.apiVersion >= VK_API_VERSION_1_3, "RX 7800 XT selection is ambiguous or lacks Vulkan 1.3");
            gpu = dev;
        }
    }
    require(gpu, "No RX 7800 XT");
    VkPhysicalDeviceSubgroupSizeControlProperties control{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties groups{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &control};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &groups};
    vkGetPhysicalDeviceProperties2(gpu, &props);
    require((groups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (groups.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) &&
            (control.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            subgroup >= control.minSubgroupSize && subgroup <= control.maxSubgroupSize, "Subgroup unsupported");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    uint32_t family = 0;
    while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        ++family;
    }
    require(family < count, "No compute queue");
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    v13.subgroupSizeControl = v13.computeFullSubgroups = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v11.storageBuffer16BitAccess = VK_TRUE;
    const float priority = 0.0f;
    const VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
    const VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v11, 0, 1, &queue_info, 0, nullptr, 0, nullptr, nullptr};
    VkDevice dev;
    check(vkCreateDevice(gpu, &device_info, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    const VkDeviceSize alignment = props.properties.limits.minStorageBufferOffsetAlignment;
    const auto align = [&](VkDeviceSize x) { return (x + alignment - 1) / alignment * alignment; };
    const std::array<VkDeviceSize, 4> sizes{size_t(ne) * 8, size_t(ne) * 4, quant_bytes, quant_bytes};
    std::array<VkDeviceSize, 4> offsets{};
    for (size_t i = 1; i < offsets.size(); ++i) {
        offsets[i] = align(offsets[i - 1] + sizes[i - 1]);
    }
    const auto bytes = offsets.back() + sizes.back();
    const VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VkBuffer buffer;
    check(vkCreateBuffer(dev, &buffer_info, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t memory_type = 0;
    while (memory_type < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << memory_type)) ||
            (mem.memoryTypes[memory_type].propertyFlags & flags) != flags)) {
        ++memory_type;
    }
    require(memory_type < mem.memoryTypeCount, "No coherent host allocation");
    const VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, memory_type};
    VkDeviceMemory memory;
    check(vkAllocateMemory(dev, &alloc, nullptr, &memory));
    check(vkBindBufferMemory(dev, buffer, memory, 0));
    void * ptr;
    check(vkMapMemory(dev, memory, 0, bytes, 0, &ptr));
    auto * raw = static_cast<unsigned char *>(ptr);
    auto * packed = static_cast<float *>(ptr);
    std::mt19937 rng(0x125a);
    for (uint32_t i = 0; i < ne * 2; ++i) {
        packed[i] = float(int(rng() % 65537) - 32768) / float(1u << (5 + i % 14));
    }
    std::fill_n(packed, 32, 0.0f);
    std::fill_n(packed + width, 32, 0.0f);
    std::memset(raw + offsets[2], 0x5a, quant_bytes);
    std::memset(raw + offsets[3], 0xa5, quant_bytes);

    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
    VkDescriptorSetLayout set_layout;
    check(vkCreateDescriptorSetLayout(dev, &set_info, nullptr, &set_layout));
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fused_quantization)};
    const VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &push};
    VkPipelineLayout layout;
    check(vkCreatePipelineLayout(dev, &layout_info, nullptr, &layout));
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
    const VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 1, &pool_size};
    VkDescriptorPool pool;
    check(vkCreateDescriptorPool(dev, &pool_info, nullptr, &pool));
    const VkDescriptorSetLayout layouts[]{set_layout, set_layout, set_layout};
    const VkDescriptorSetAllocateInfo alloc_sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 3, layouts};
    VkDescriptorSet sets[3];
    check(vkAllocateDescriptorSets(dev, &alloc_sets, sets));
    VkPipeline pipelines[3];
    const VkSpecializationMapEntry entry{0, 0, sizeof(subgroup)};
    const VkSpecializationInfo spec{1, &entry, sizeof(subgroup), &subgroup};
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size_info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                                                                      nullptr, subgroup};
    constexpr unsigned ranges[3][2]{{0, 1}, {1, 2}, {0, 3}};
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < 2; ++j) {
            const auto idx = ranges[i][j];
            const VkDescriptorBufferInfo range{buffer, offsets[idx], sizes[idx]};
            const VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[i], j, 0, 1,
                                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &range, nullptr};
            vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
        }
        const auto module = shader(dev, argv[i + 1]);
        const VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, i ? &size_info : nullptr,
            VkPipelineShaderStageCreateFlags(i ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0),
            VK_SHADER_STAGE_COMPUTE_BIT, module, "main", i ? &spec : nullptr};
        const VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, layout, VK_NULL_HANDLE, -1};
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &pipelines[i]));
        vkDestroyShaderModule(dev, module, nullptr);
    }

    const VkCommandPoolCreateInfo cmd_pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
    VkCommandPool cmd_pool;
    check(vkCreateCommandPool(dev, &cmd_pool_info, nullptr, &cmd_pool));
    const VkCommandBufferAllocateInfo cmd_alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(dev, &cmd_alloc, &cmd));
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    check(vkBeginCommandBuffer(cmd, &begin));
    const auto dispatch = [&](unsigned i, const auto & pc, uint32_t x, uint32_t y) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[i]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[i], 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, x, y, 1);
    };
    const auto barrier = [&](VkPipelineStageFlags stage, VkAccessFlags access) {
        const VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, access};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stage, 0, 1, &b, 0, nullptr, 0, nullptr);
    };
    const auto denom = 4 * subgroup;
    const quantization quant{ne, (ne + denom - 1) / denom};
    const auto dispatch_x = std::min({quant.blocks, props.properties.limits.maxComputeWorkGroupCount[0], rows == 257 ? 101u : 65535u});
    dispatch(0, activation{width}, width / 128, rows);
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    dispatch(1, quant, dispatch_x, 1);
    dispatch(2, fused_quantization{quant, {width / 4}}, dispatch_x, 1);
    barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    check(vkEndCommandBuffer(cmd));
    const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    check(vkQueueWaitIdle(queue));

    const auto * a = raw + offsets[2];
    const auto * b = raw + offsets[3];
    require(std::all_of(a, a + 4, [](auto c) { return c == 0; }) &&
            std::all_of(a + 16, a + 48, [](auto c) { return c == 0; }), "Zero block is invalid");
    const auto mismatches = std::inner_product(a, a + quant_bytes, b, size_t(0), std::plus<size_t>(), std::not_equal_to<unsigned char>());
    std::printf("subgroup=%u rows=%u bytes=%zu differing=%zu\n", subgroup, rows, quant_bytes, mismatches);
    vkUnmapMemory(dev, memory);
    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    for (auto p : pipelines) {
        vkDestroyPipeline(dev, p, nullptr);
    }
    vkDestroyDescriptorPool(dev, pool, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
    vkDestroyBuffer(dev, buffer, nullptr);
    vkFreeMemory(dev, memory, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return mismatches != 0;
}
