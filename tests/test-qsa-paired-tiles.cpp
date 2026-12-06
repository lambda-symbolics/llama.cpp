#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr uint32_t kv_heads = 2;
constexpr uint32_t words = 68;
constexpr uint32_t invalid = UINT32_MAX;
constexpr uint32_t batch = 512;
constexpr uint32_t picks = 512;
constexpr uint32_t capacity = picks * 4 + 3;
constexpr uint32_t guard = 16;
constexpr uint32_t guard_value = 0x7ac01355;

struct shape {
    uint32_t cells, queries, slots;
};

struct workload {
    uint32_t cells, common_picks;
};

// The average pair intersection was measured before score filtering.
constexpr workload cases[] = {{16384, 405}, {32768, 348}, {77824, 250}, {131072, 266}};

struct input {
    shape sizes;
    std::vector<uint32_t> rows;
};

input make_rows(workload w) {
    input in{{w.cells, batch, capacity}, {}};
    const uint32_t first = w.cells - batch;
    std::vector<uint32_t> pools(first / 4 - 1);
    std::iota(pools.begin(), pools.end(), 0);
    std::mt19937 rng(48161);
    for (uint32_t pair = 0; pair < batch; pair += 2) {
        std::shuffle(pools.begin(), pools.end(), rng);
        for (uint32_t side = 0; side < 2; ++side) {
            const size_t start = in.rows.size();
            for (uint32_t i = 0; i < picks; ++i) {
                uint32_t base = 4 * pools[i + (i >= w.common_picks ? side * (picks - w.common_picks) : 0)];
                for (uint32_t k = 0; k < 4; ++k) {
                    in.rows.push_back(base + k);
                }
            }
            const uint32_t query_cell = first + pair + side;
            const uint32_t tails = query_cell % 4;
            for (uint32_t k = 0; k < tails; ++k) {
                in.rows.push_back(query_cell - k);
            }
            std::sort(in.rows.begin() + start, in.rows.end());
            in.rows.resize(start + capacity, invalid);
        }
    }
    return in;
}

uint32_t tiles(shape s, uint32_t tile) {
    return (s.slots + tile - 1) / tile;
}

struct overlap {
    uint64_t visits, intersection, same_tile;
};

overlap count_overlap(const input & in, uint32_t tile) {
    const auto s = in.sizes;
    overlap count{};
    for (uint32_t q = 0; q < s.queries; ++q) {
        const auto first = in.rows.begin() + size_t(q) * s.slots;
        const auto end = std::lower_bound(first, first + s.slots, s.cells);
        count.visits += end - first;
        if (q % 2 == 0) {
            continue;
        }
        const auto prev = first - s.slots;
        for (auto it = first; it != end; ++it) {
            auto found = std::lower_bound(prev, first, *it);
            if (found != first && *found == *it) {
                ++count.intersection;
                count.same_tile += (found - prev) / tile == (it - first) / tile;
            }
        }
    }
    return count;
}

std::vector<uint32_t> reference(const input & in, const std::vector<uint32_t> & k,
        const std::vector<uint32_t> & v, uint32_t tile) {
    const auto s = in.sizes;
    const uint32_t tile_count = tiles(s, tile);
    std::vector<uint32_t> out(size_t(s.queries) * kv_heads * tile_count + guard, guard_value);
    for (uint32_t q = 0; q < s.queries; ++q) {
        for (uint32_t h = 0; h < kv_heads; ++h) {
            const size_t out_base = (q * kv_heads + h) * tile_count;
            std::fill_n(out.begin() + out_base, tile_count, 0);
            for (uint32_t slot = 0; slot < s.slots; ++slot) {
                const uint32_t cell = in.rows[q * s.slots + slot];
                if (cell >= s.cells) {
                    break;
                }
                const uint32_t address = (cell * kv_heads + h) * words;
                for (uint32_t w = 0; w < words; ++w) {
                    out[out_base + slot / tile] += (k[address + w] + 0x9e3779b9u * v[address + w]) *
                        (1 + 2 * (slot * words + w));
                }
            }
        }
    }
    return out;
}

struct buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer gpu;
    uint32_t * mapped;
};

struct fixture {
    vk::UniqueInstance instance;
    vk::PhysicalDevice physical;
    vk::PhysicalDeviceProperties props;
    uint32_t family, timestamp_bits;
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::UniqueCommandPool pool;
    vk::UniqueDescriptorSetLayout bindings;
    vk::UniquePipelineLayout layout;
    vk::UniqueShaderModule shader;

    explicit fixture(const char * shader_path) {
        const vk::ApplicationInfo app("qsa-paired-tiles", 0, nullptr, 0, VK_API_VERSION_1_3);
        instance = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
        for (auto p : instance->enumeratePhysicalDevices()) {
            auto info = p.getProperties();
            if (info.vendorID == 0x1002 && info.deviceID == 0x747e && std::strstr(info.deviceName, "RX 7800 XT")) {
                assert(!physical);
                physical = p;
                props = info;
            }
        }
        assert(physical && props.apiVersion >= VK_API_VERSION_1_3);
        const auto subgroup = physical.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceSubgroupProperties>();
        const auto & sg = subgroup.get<vk::PhysicalDeviceSubgroupProperties>();
        assert((sg.supportedStages & vk::ShaderStageFlagBits::eCompute) &&
                (sg.supportedOperations & vk::SubgroupFeatureFlagBits::eArithmetic));
        const auto families = physical.getQueueFamilyProperties();
        family = 0;
        while (family < families.size() && (!(families[family].queueFlags & vk::QueueFlagBits::eCompute) ||
                !families[family].timestampValidBits)) {
            ++family;
        }
        assert(family < families.size());
        timestamp_bits = families[family].timestampValidBits;
        const float priority = 1;
        const vk::DeviceQueueCreateInfo qinfo({}, family, 1, &priority);
        device = physical.createDeviceUnique(vk::DeviceCreateInfo({}, qinfo));
        queue = device->getQueue(family, 0);
        pool = device->createCommandPoolUnique(vk::CommandPoolCreateInfo({}, family));
        std::array<vk::DescriptorSetLayoutBinding, 4> bs;
        for (uint32_t i = 0; i < bs.size(); ++i) {
            bs[i] = {i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute};
        }
        bindings = device->createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, bs));
        const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0, sizeof(shape));
        layout = device->createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({}, *bindings, range));
        std::ifstream file(shader_path, std::ios::binary | std::ios::ate);
        assert(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
        std::vector<uint32_t> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        assert(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));
        shader = device->createShaderModuleUnique(vk::ShaderModuleCreateInfo({}, code));
        std::printf("device=%s subgroup=%u\n", props.deviceName.data(), sg.subgroupSize);
    }

    buffer allocate(size_t size) const {
        buffer out{};
        out.gpu = device->createBufferUnique(vk::BufferCreateInfo({}, size, vk::BufferUsageFlagBits::eStorageBuffer));
        const auto req = device->getBufferMemoryRequirements(*out.gpu);
        const auto mem = physical.getMemoryProperties();
        const auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
            vk::MemoryPropertyFlagBits::eDeviceLocal;
        uint32_t index = 0;
        while (index < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << index)) ||
                (mem.memoryTypes[index].propertyFlags & flags) != flags)) {
            ++index;
        }
        assert(index < mem.memoryTypeCount);
        out.memory = device->allocateMemoryUnique(vk::MemoryAllocateInfo(req.size, index));
        device->bindBufferMemory(*out.gpu, *out.memory, 0);
        out.mapped = static_cast<uint32_t *>(device->mapMemory(*out.memory, 0, size));
        return out;
    }

    vk::UniquePipeline pipeline(uint32_t share, uint32_t tile) const {
        assert((2 * tile * words + 3 * tile + 128) * 4 <= props.limits.maxComputeSharedMemorySize);
        const std::array<uint32_t, 2> data = {share, tile};
        const std::array<vk::SpecializationMapEntry, 2> entries = {{{0, 0, 4}, {1, 4, 4}}};
        const vk::SpecializationInfo spec(entries.size(), entries.data(), sizeof(data), data.data());
        const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *shader, "main", &spec);
        return device->createComputePipelineUnique({}, vk::ComputePipelineCreateInfo({}, stage, *layout)).value;
    }

    void run(const input & in, uint32_t tile, uint32_t samples) const {
        const auto s = in.sizes;
        const uint32_t groups_x = tiles(s, tile);
        const size_t n_words = size_t(s.cells) * kv_heads * words;
        std::mt19937 rng(48162);
        std::vector<uint32_t> k(n_words), v(n_words);
        for (size_t i = 0; i < n_words; ++i) {
            k[i] = rng();
            v[i] = rng();
        }
        const auto expected = reference(in, k, v, tile);
        const std::array<size_t, 4> sizes = {in.rows.size() * 4, n_words * 4, n_words * 4, expected.size() * 4};
        const std::array<buffer, 4> buffers = {allocate(sizes[0]), allocate(sizes[1]), allocate(sizes[2]), allocate(sizes[3])};
        std::memcpy(buffers[0].mapped, in.rows.data(), sizes[0]);
        std::memcpy(buffers[1].mapped, k.data(), sizes[1]);
        std::memcpy(buffers[2].mapped, v.data(), sizes[2]);
        const vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, buffers.size());
        const auto descriptors = device->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo({}, 1, ps));
        const auto set = device->allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*descriptors, *bindings)).front();
        std::array<vk::DescriptorBufferInfo, 4> bi;
        std::array<vk::WriteDescriptorSet, 4> writes;
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            bi[i] = vk::DescriptorBufferInfo(*buffers[i].gpu, 0, sizes[i]);
            writes[i] = {set, i, 0, vk::DescriptorType::eStorageBuffer, {}, bi[i]};
        }
        device->updateDescriptorSets(writes, {});
        const std::array<vk::UniquePipeline, 2> pipes = {pipeline(0, tile), pipeline(1, tile)};
        const auto query = device->createQueryPoolUnique(vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2));
        const auto fence = device->createFenceUnique({});
        const auto commands = device->allocateCommandBuffersUnique(vk::CommandBufferAllocateInfo(*pool, vk::CommandBufferLevel::ePrimary, 2));
        for (uint32_t arm = 0; arm < 2; ++arm) {
            auto cmd = *commands[arm];
            cmd.begin(vk::CommandBufferBeginInfo());
            cmd.resetQueryPool(*query, 0, 2);
            const vk::MemoryBarrier upload(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eHost, vk::PipelineStageFlagBits::eComputeShader, {}, upload, {}, {});
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipes[arm]);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
            cmd.pushConstants<shape>(*layout, vk::ShaderStageFlagBits::eCompute, 0, s);
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *query, 0);
            cmd.dispatch(groups_x, arm ? (s.queries + 1) / 2 : s.queries, kv_heads);
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *query, 1);
            const vk::MemoryBarrier download(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, download, {}, {});
            cmd.end();
        }
        const uint64_t mask = timestamp_bits == 64 ? UINT64_MAX : (uint64_t(1) << timestamp_bits) - 1;
        auto dispatch = [&](uint32_t arm) {
            std::fill_n(buffers[3].mapped, expected.size(), guard_value);
            const vk::SubmitInfo submit({}, {}, *commands[arm]);
            queue.submit(submit, *fence);
            if (device->waitForFences(*fence, true, 60000000000ull) != vk::Result::eSuccess) {
                std::abort();
            }
            assert(std::equal(expected.begin(), expected.end(), buffers[3].mapped));
            auto time = device->getQueryPoolResults<uint64_t>(*query, 0, 2, 16, 8, vk::QueryResultFlagBits::e64);
            assert(time.result == vk::Result::eSuccess);
            device->resetFences(*fence);
            return double((time.value[1] - time.value[0]) & mask) * props.limits.timestampPeriod / 1000;
        };
        std::array<std::vector<double>, 2> us;
        for (uint32_t arm : {0, 1}) {
            dispatch(arm);
        }
        for (uint32_t i = 0; i < samples; i += 2) {
            for (uint32_t arm : {0, 1, 1, 0}) {
                us[arm].push_back(dispatch(arm));
            }
        }
        const auto n = count_overlap(in, tile);
        std::printf("depth=%u queries=%u slots=%u tile=%u visits=%llu intersection=%llu same_tile=%llu",
            s.cells, s.queries, s.slots, tile, static_cast<unsigned long long>(n.visits),
            static_cast<unsigned long long>(n.intersection), static_cast<unsigned long long>(n.same_tile));
        for (auto & a : us) {
            if (!a.empty()) {
                std::sort(a.begin(), a.end());
                std::printf(" %.3f", (a[a.size() / 2 - 1] + a[a.size() / 2]) / 2);
            }
        }
        std::puts(" exact");
    }
};
} // namespace

int main(int argc, char ** argv) {
    assert(argc == 2);
    const input edge{{64, 5, 5}, {
        0, 5, 12, 14, invalid,
        2, 5, 12, 13, 14,
        invalid, invalid, invalid, invalid, invalid,
        0, 1, 2, 3, 4,
        60, 61, 62, 63, invalid,
    }};
    const auto check = count_overlap(edge, 4);
    assert(check.visits == 18 && check.intersection == 3 && check.same_tile == 2);
    if (std::string_view(argv[1]) == "--inputs-only") {
        for (const auto w : cases) {
            const auto in = make_rows(w);
            for (uint32_t tile : {16, 32, 64}) {
                const auto n = count_overlap(in, tile);
                assert(n.intersection >= batch / 2 * w.common_picks * 4);
                std::printf("depth=%u tile=%u same-slot-tile reuse=%.2f%% (whole-pair %.2f%%)\n",
                    w.cells, tile, 100.0 * n.same_tile / n.visits, 100.0 * n.intersection / n.visits);
            }
        }
        return 0;
    }
    const fixture gpu(argv[1]);
    gpu.run(edge, 4, 0);
    for (const auto w : cases) {
        const auto in = make_rows(w);
        for (uint32_t tile : {16, 32, 64}) {
            gpu.run(in, tile, 10);
        }
    }
}