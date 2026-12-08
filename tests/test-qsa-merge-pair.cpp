#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr uint32_t invalid = UINT32_MAX;
constexpr uint32_t guard = 0xcdcdcdcdu;
constexpr uint32_t guard_words = 16;
using row = std::vector<uint32_t>;

struct params {
    uint32_t queries, slots, dedup;
};

struct buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer handle;
    uint32_t * mapped;
};

struct fixture {
    vk::UniqueInstance instance;
    vk::PhysicalDevice physical;
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::UniqueCommandPool pool;
    vk::UniqueDescriptorSetLayout bindings;
    vk::UniquePipelineLayout layout;
    vk::UniquePipeline pipeline;

    fixture(const char * shader, uint32_t ordinal) {
        const vk::ApplicationInfo app("qsa-merge-pair", 0, nullptr, 0, VK_API_VERSION_1_3);
        instance = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
        physical = instance->enumeratePhysicalDevices().at(ordinal);
        const auto info = physical.getProperties();
        assert(info.apiVersion >= VK_API_VERSION_1_3);
        assert(info.limits.maxComputeSharedMemorySize >= (2 * 2051 + 64) * sizeof(uint32_t));
        const auto queues = physical.getQueueFamilyProperties();
        uint32_t family = 0;
        while (family < queues.size() && !(queues[family].queueFlags & vk::QueueFlagBits::eCompute)) {
            ++family;
        }
        assert(family < queues.size());
        const float priority = 1;
        const vk::DeviceQueueCreateInfo qinfo({}, family, 1, &priority);
        device = physical.createDeviceUnique(vk::DeviceCreateInfo({}, qinfo));
        queue = device->getQueue(family, 0);
        pool = device->createCommandPoolUnique(vk::CommandPoolCreateInfo({}, family));
        const std::array<vk::DescriptorSetLayoutBinding, 2> bs = {{
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        }};
        bindings = device->createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, bs));
        const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0, sizeof(params));
        layout = device->createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({}, *bindings, range));
        std::ifstream file(shader, std::ios::binary | std::ios::ate);
        assert(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
        std::vector<uint32_t> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        assert(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));
        const auto module = device->createShaderModuleUnique(vk::ShaderModuleCreateInfo({}, code));
        const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *module, "main");
        pipeline = device->createComputePipelineUnique({}, vk::ComputePipelineCreateInfo({}, stage, *layout)).value;
        std::printf("device: %s (%04x:%04x)\n", info.deviceName.data(), info.vendorID, info.deviceID);
    }

    buffer allocate(size_t size) const {
        buffer out{};
        out.handle = device->createBufferUnique(vk::BufferCreateInfo({}, size, vk::BufferUsageFlagBits::eStorageBuffer));
        const auto req = device->getBufferMemoryRequirements(*out.handle);
        const auto mem = physical.getMemoryProperties();
        const auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        uint32_t index = 0;
        while (index < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << index)) ||
                (mem.memoryTypes[index].propertyFlags & flags) != flags)) {
            ++index;
        }
        assert(index < mem.memoryTypeCount);
        out.memory = device->allocateMemoryUnique(vk::MemoryAllocateInfo(req.size, index));
        device->bindBufferMemory(*out.handle, *out.memory, 0);
        out.mapped = static_cast<uint32_t *>(device->mapMemory(*out.memory, 0, size));
        return out;
    }

    row run(const row & in, params p) const {
        const uint32_t groups = (p.queries + 1) / 2;
        const size_t words = size_t(groups) * (2 * p.slots + 1);
        const auto input = allocate(in.size() * 4);
        const auto output = allocate((words + guard_words) * 4);
        std::copy(in.begin(), in.end(), input.mapped);
        std::fill_n(output.mapped, words + guard_words, guard);
        const vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, 2);
        const auto descriptors = device->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo({}, 1, ps));
        const auto set = device->allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descriptors, *bindings)).front();
        const std::array<vk::DescriptorBufferInfo, 2> bi = {{
            {*input.handle, 0, in.size() * 4}, {*output.handle, 0, (words + guard_words) * 4},
        }};
        const std::array<vk::WriteDescriptorSet, 2> writes = {{
            {set, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bi[0]},
            {set, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bi[1]},
        }};
        device->updateDescriptorSets(writes, {});
        const auto cmd = device->allocateCommandBuffersUnique(vk::CommandBufferAllocateInfo(*pool, vk::CommandBufferLevel::ePrimary, 1));
        const auto & cb = cmd.front();
        cb->begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
        cb->bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cb->bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        cb->pushConstants<params>(*layout, vk::ShaderStageFlagBits::eCompute, 0, p);
        cb->dispatch(groups, 1, 1);
        const vk::MemoryBarrier visible(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
        cb->pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, visible, {}, {});
        cb->end();
        const auto fence = device->createFenceUnique({});
        queue.submit(vk::SubmitInfo({}, {}, *cb), *fence);
        const auto status = device->waitForFences(*fence, true, UINT64_MAX);
        assert(status == vk::Result::eSuccess);
        assert(std::all_of(output.mapped + words, output.mapped + words + guard_words, [](uint32_t x) { return x == guard; }));
        row result(output.mapped, output.mapped + words);
        device->unmapMemory(*output.memory);
        device->unmapMemory(*input.memory);
        return result;
    }
};

size_t check(const fixture & gpu, const std::vector<row> & queries, uint32_t slots, bool dedup) {
    row input(queries.size() * slots, invalid);
    for (size_t q = 0; q < queries.size(); ++q) {
        const auto & r = queries[q];
        assert(r.size() <= slots && std::is_sorted(r.begin(), r.end()));
        assert(std::adjacent_find(r.begin(), r.end()) == r.end());
        assert(r.empty() || r.back() < (1u << 30));
        std::copy(r.begin(), r.end(), input.begin() + q * slots);
    }
    const auto out = gpu.run(input, {uint32_t(queries.size()), slots, dedup});
    const row empty;
    size_t entries = 0;
    for (size_t q = 0; q < queries.size(); q += 2) {
        const auto & a = queries[q];
        const auto & b = q + 1 < queries.size() ? queries[q + 1] : empty;
        row both;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
        const size_t base = (q / 2) * (2 * slots + 1);
        assert(out[base] == a.size() + b.size() - (dedup ? both.size() : 0));
        row left, right;
        for (size_t i = 0; i < out[base]; ++i) {
            const uint32_t packed = out[base + 1 + i];
            assert(packed != invalid && (packed & 3) && (dedup || (packed & 3) != 3));
            if (i > 0) {
                const uint32_t prev = out[base + i];
                assert(dedup ? (packed >> 2) > (prev >> 2) : packed > prev);
            }
            if (packed & 1) { left.push_back(packed >> 2); }
            if (packed & 2) { right.push_back(packed >> 2); }
        }
        assert(left == a && right == b);
        for (size_t i = out[base]; i < 2 * slots; ++i) {
            assert(out[base + 1 + i] == invalid);
        }
        entries += out[base];
    }
    return entries;
}

std::vector<row> deep_queries() {
    constexpr uint32_t depth = 131072, queries = 512, picks = 512, shared = 266;
    row pools((depth - queries) / 4 - 1);
    std::iota(pools.begin(), pools.end(), 0);
    std::mt19937 rng(48161);
    std::vector<row> out(queries);
    for (uint32_t q = 0; q < queries; q += 2) {
        std::shuffle(pools.begin(), pools.end(), rng);
        for (uint32_t side = 0; side < 2; ++side) {
            auto & r = out[q + side];
            for (uint32_t i = 0; i < picks; ++i) {
                const uint32_t base = 4 * pools[i + (i >= shared ? side * (picks - shared) : 0)];
                for (uint32_t k = 0; k < 4; ++k) { r.push_back(base + k); }
            }
            const uint32_t cell = depth - queries + q + side;
            for (uint32_t i = 0; i < cell % 4; ++i) { r.push_back(cell - i); }
            std::sort(r.begin(), r.end());
        }
    }
    return out;
}
} // namespace

int main(int argc, char ** argv) {
    assert(argc == 3);
    const fixture gpu(argv[1], std::stoul(argv[2]));
    const std::vector<row> edge = {{}, {}, {2, 4}, {}, {}, {1, 5}, {0, 2}, {0, 2}, {1, 3}, {2, 4},
                                  {1, 2, 4, 9}, {4, 7, 9, 10}, {31}};
    row repeated(65);
    std::iota(repeated.begin(), repeated.end(), 10);
    const std::vector<row> boundaries = {repeated, repeated, {40}, repeated, repeated, {74}};
    const auto deep = deep_queries();
    for (bool dedup : {false, true}) {
        assert(check(gpu, edge, 4, dedup) == (dedup ? 17 : 21));
        assert(check(gpu, {{5}, {5}}, 1, dedup) == (dedup ? 1 : 2));
        assert(check(gpu, boundaries, 65, dedup) == (dedup ? 195 : 262));
        const size_t visits = check(gpu, deep, 2051, dedup);
        assert(visits == (dedup ? 776704 : 1049344));
        std::printf("%s: %zu visits at depth 131072\n", dedup ? "union" : "duplicate merge", visits);
    }
    std::puts("Membership, ordering, padding and output guards passed in both modes.");
}
