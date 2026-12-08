#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr uint32_t width = 256, ratio = 8, tile = 64;
constexpr uint32_t f16 = 1, q8_0 = 8;
constexpr uint32_t invalid = UINT32_MAX;
constexpr float guard = -654321.0f;
constexpr float tolerance = 0.003f;
constexpr float scale = 1.0f / 16;
using row = std::vector<uint32_t>;

struct q8_block {
    uint16_t scale_bits;
    int8_t qs[32];
};
static_assert(sizeof(q8_block) == 34);

struct attn_params {
    uint32_t n, kv, ne1, ne2, ne3, neq2, n_kv_cache, nek2, nek3, nev2, nev3, nem1, nem2, nem3;
    uint32_t nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23;
    float scale, max_bias, logit_softcap;
    uint32_t mask_n_head_log2;
    float m0, m1;
    uint32_t gqa_ratio, split_kv, k_num;
};
static_assert(sizeof(attn_params) == 128);

struct buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer handle;
    size_t bytes;
};

struct pipeline {
    vk::UniqueDescriptorSetLayout bindings;
    vk::UniquePipelineLayout layout;
    vk::UniquePipeline state;
    vk::DescriptorSet set;
};

struct fixture {
    vk::UniqueInstance instance;
    vk::PhysicalDevice physical;
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::UniqueCommandPool pool;
    vk::UniqueCommandBuffer command;
    vk::UniqueDescriptorPool descriptors;
    vk::UniqueQueryPool timestamps;
    float timestamp_ns;
    uint32_t timestamp_bits;

    explicit fixture(uint32_t ordinal) {
        const vk::ApplicationInfo app("qsa-pair-attn", 0, nullptr, 0, VK_API_VERSION_1_3);
        instance = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
        physical = instance->enumeratePhysicalDevices().at(ordinal);
        const auto info = physical.getProperties();
        assert(info.apiVersion >= VK_API_VERSION_1_3);
        timestamp_ns = info.limits.timestampPeriod;
        const auto queues = physical.getQueueFamilyProperties();
        const auto it = std::find_if(queues.begin(), queues.end(), [](const auto & q) {
            return bool(q.queueFlags & vk::QueueFlagBits::eCompute) && q.timestampValidBits != 0;
        });
        assert(it != queues.end());
        const uint32_t family = uint32_t(it - queues.begin());
        timestamp_bits = it->timestampValidBits;
        const float priority = 1;
        const vk::DeviceQueueCreateInfo qinfo({}, family, 1, &priority);
        const char * extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        using features = vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features,
            vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>;
        const auto available = physical.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features,
            vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>();
        features enabled;
        auto & v11 = enabled.get<vk::PhysicalDeviceVulkan11Features>();
        auto & v12 = enabled.get<vk::PhysicalDeviceVulkan12Features>();
        auto & v13 = enabled.get<vk::PhysicalDeviceVulkan13Features>();
        v11.storageBuffer16BitAccess = true;
        v12.storageBuffer8BitAccess = true;
        v12.shaderFloat16 = true;
        v12.shaderInt8 = true;
        v12.vulkanMemoryModel = true;
        v13.maintenance4 = true;
        v13.subgroupSizeControl = true;
        v13.computeFullSubgroups = true;
        enabled.get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>().cooperativeMatrix = true;
        assert(available.get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>().cooperativeMatrix);
        const vk::DeviceCreateInfo dinfo({}, qinfo, {}, extensions, nullptr, &enabled.get<vk::PhysicalDeviceFeatures2>());
        device = physical.createDeviceUnique(dinfo);
        queue = device->getQueue(family, 0);
        pool = device->createCommandPoolUnique(vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family));
        command = std::move(device->allocateCommandBuffersUnique({*pool, vk::CommandBufferLevel::ePrimary, 1}).front());
        timestamps = device->createQueryPoolUnique({{}, vk::QueryType::eTimestamp, 4});
        std::printf("device: %s (%04x:%04x)\n", info.deviceName.data(), info.vendorID, info.deviceID);
    }

    void reset_descriptors() {
        const vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, 128);
        descriptors = device->createDescriptorPoolUnique({{}, 24, ps});
    }

    buffer allocate(size_t bytes, bool host = false) const {
        const auto access = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc |
                            vk::BufferUsageFlagBits::eStorageBuffer;
        buffer out{{}, device->createBufferUnique({{}, bytes, access}), bytes};
        const auto req = device->getBufferMemoryRequirements(*out.handle);
        const auto mem = physical.getMemoryProperties();
        const auto flags = host ? vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
                                : vk::MemoryPropertyFlagBits::eDeviceLocal;
        uint32_t index = 0;
        while (index < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << index)) ||
               (mem.memoryTypes[index].propertyFlags & flags) != flags)) {
            ++index;
        }
        assert(index < mem.memoryTypeCount);
        out.memory = device->allocateMemoryUnique({req.size, index});
        device->bindBufferMemory(*out.handle, *out.memory, 0);
        return out;
    }

    void begin() const {
        command->reset();
        command->begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    }

    void finish() const {
        command->end();
        queue.submit(vk::SubmitInfo({}, {}, *command));
        queue.waitIdle();
    }

    void sync(vk::PipelineStageFlags src, vk::PipelineStageFlags dst, vk::AccessFlags write, vk::AccessFlags read) const {
        command->pipelineBarrier(src, dst, {}, vk::MemoryBarrier(write, read), {}, {});
    }

    void compute_barrier() const {
        sync(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader,
             vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    }

    template<class T> void upload(const buffer & dst, const std::vector<T> & values) const {
        const size_t bytes = sizeof(T) * values.size();
        assert(bytes <= dst.bytes);
        const auto staging = allocate(bytes, true);
        std::memcpy(device->mapMemory(*staging.memory, 0, bytes), values.data(), bytes);
        device->unmapMemory(*staging.memory);
        begin();
        command->copyBuffer(*staging.handle, *dst.handle, vk::BufferCopy(0, 0, bytes));
        sync(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
             vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
        finish();
    }

    std::vector<float> read(const buffer & src) const {
        const auto staging = allocate(src.bytes, true);
        begin();
        sync(vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
             vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
             vk::AccessFlagBits::eTransferRead);
        command->copyBuffer(*src.handle, *staging.handle, vk::BufferCopy(0, 0, src.bytes));
        sync(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
             vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eHostRead);
        finish();
        const auto * data = static_cast<const float *>(device->mapMemory(*staging.memory, 0, src.bytes));
        std::vector<float> result(data, data + src.bytes / sizeof(float));
        device->unmapMemory(*staging.memory);
        return result;
    }

    pipeline make(const std::string & path, const std::vector<const buffer *> & buffers, uint32_t push_bytes,
                  const std::vector<uint32_t> & constants = {}, bool wave64 = false) const {
        constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
        constexpr auto ssbo = vk::DescriptorType::eStorageBuffer;
        std::vector<vk::DescriptorSetLayoutBinding> bs;
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            bs.emplace_back(i, ssbo, 1, compute);
        }
        pipeline p;
        p.bindings = device->createDescriptorSetLayoutUnique({{}, bs});
        const vk::PushConstantRange range(compute, 0, push_bytes);
        p.layout = device->createPipelineLayoutUnique({{}, *p.bindings, range});
        p.set = device->allocateDescriptorSets({*descriptors, *p.bindings}).front();
        std::vector<vk::DescriptorBufferInfo> infos;
        for (auto * b : buffers) {
            infos.emplace_back(*b->handle, 0, b->bytes);
        }
        std::vector<vk::WriteDescriptorSet> writes;
        for (uint32_t i = 0; i < infos.size(); ++i) {
            writes.emplace_back(p.set, i, 0, 1, ssbo, nullptr, &infos[i]);
        }
        device->updateDescriptorSets(writes, {});
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        assert(file && file.tellg() > 0 && size_t(file.tellg()) % 4 == 0);
        std::vector<uint32_t> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        assert(file.read(reinterpret_cast<char *>(code.data()), std::streamsize(code.size() * 4)));
        auto module = device->createShaderModuleUnique({{}, code});
        std::vector<vk::SpecializationMapEntry> entries;
        for (uint32_t i = 0; i < constants.size(); ++i) {
            entries.emplace_back(i, i * sizeof(uint32_t), sizeof(uint32_t));
        }
        const vk::SpecializationInfo specs(uint32_t(entries.size()), entries.data(),
                                            constants.size() * sizeof(uint32_t), constants.data());
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup(64);
        const auto flags = wave64 ? vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups : vk::PipelineShaderStageCreateFlags{};
        const vk::PipelineShaderStageCreateInfo stage(flags, compute, *module, "main", entries.empty() ? nullptr : &specs,
                                                     wave64 ? &subgroup : nullptr);
        p.state = device->createComputePipelineUnique({}, {{}, stage, *p.layout}).value;
        return p;
    }

    template<class T> void dispatch(const pipeline & p, const T & args, uint32_t x, uint32_t y = 1, uint32_t z = 1) const {
        command->bindPipeline(vk::PipelineBindPoint::eCompute, *p.state);
        command->bindDescriptorSets(vk::PipelineBindPoint::eCompute, *p.layout, 0, p.set, {});
        command->pushConstants<T>(*p.layout, vk::ShaderStageFlagBits::eCompute, 0, args);
        command->dispatch(x, y, z);
    }

    void stamp(uint32_t idx) const { command->writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, *timestamps, idx); }

    double elapsed(uint32_t first, uint32_t last) const {
        const auto result = device->getQueryPoolResults<uint64_t>(*timestamps, first, last + 1 - first,
            (last + 1 - first) * sizeof(uint64_t), sizeof(uint64_t), vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
        assert(result.result == vk::Result::eSuccess);
        const uint64_t mask = UINT64_MAX >> (64 - timestamp_bits);
        return double((result.value.back() - result.value.front()) & mask) * timestamp_ns / 1000;
    }
};

std::vector<row> deep_queries(uint32_t depth, uint32_t queries, uint32_t shared) {
    constexpr uint32_t picks = 512;
    row pools((depth - queries) / 4 - 1);
    std::iota(pools.begin(), pools.end(), 0);
    std::mt19937 rng(48161);
    std::vector<row> result(queries);
    for (uint32_t q = 0; q < queries; q += 2) {
        std::shuffle(pools.begin(), pools.end(), rng);
        for (uint32_t side = 0; side < 2 && q + side < queries; ++side) {
            auto & r = result[q + side];
            for (uint32_t i = 0; i < picks; ++i) {
                const uint32_t base = 4 * pools[i + (i >= shared ? side * (picks - shared) : 0)];
                for (uint32_t k = 0; k < 4; ++k) { r.push_back(base + k); }
            }
            const uint32_t cell = depth - queries + q + side;
            for (uint32_t i = 0; i < cell % 4; ++i) { r.push_back(cell - i); }
            std::sort(r.begin(), r.end());
        }
    }
    return result;
}

std::vector<row> edge_queries() {
    std::vector<row> result(11);
    for (uint32_t k = 0; k < 130; ++k) {
        result[3].push_back(2 * k);
        result[4].push_back(3 * k);
        result[6].push_back(2 * k + 1);
        result[7].push_back(2 * k + 1);
        if (k >= 65) { result[5].push_back(3 * k + 128); }
        if (k < 80) { result[8].push_back(2 * k); }
        if (k < 43) { result[9].push_back(2 * k + 1); }
    }
    result[2] = {511};
    result[10] = {1, 257, 510};
    return result;
}

float decode(const std::vector<q8_block> & data, size_t index) {
    const auto & b = data[index / 32];
    return (1.0f + 0.25f * ((b.scale_bits & 0x3ff) / 256)) * (1.0f / 128) * b.qs[index % 32];
}

int bias(uint32_t query, uint32_t cell) {
    if ((cell + 3 * query) % 17 == 0) { return -4; }
    return int((11 * query + cell) % 7) - 3;
}

void oracle(const std::vector<float> & actual, const std::vector<float> & q, const std::vector<q8_block> & k,
            const std::vector<q8_block> & v, const std::vector<row> & rows, uint32_t kv_heads, bool mask) {
    const uint32_t heads = kv_heads * ratio;
    const uint32_t queries = uint32_t(rows.size());
    float max_error = 0;
    double squared_error = 0, energy = 0;
    uint32_t checked = 0;
    for (uint32_t query = 0; query < queries; query += queries < 32 ? 1 : 29) {
        ++checked;
        for (uint32_t head = 0; head < heads; ++head) {
            std::array<double, width> weighted{};
            double sum = 0;
            for (uint32_t cell : rows[query]) {
                const int m = mask ? bias(query, cell) : 0;
                if (m == -4) { continue; }
                const size_t base = (size_t(cell) * kv_heads + head / ratio) * width;
                double dot = 0;
                for (uint32_t d = 0; d < width; ++d) {
                    dot += double(q[(size_t(query) * heads + head) * width + d]) * decode(k, base + d);
                }
                const double w = std::exp(dot * scale + m * 0.125);
                sum += w;
                for (uint32_t d = 0; d < width; ++d) { weighted[d] += w * decode(v, base + d); }
            }
            for (uint32_t d = 0; d < width; ++d) {
                const float val = actual[(size_t(query) * heads + head) * width + d];
                const double ref = sum == 0 ? 0 : weighted[d] / sum;
                const double err = std::abs(val - ref);
                max_error = std::max(max_error, float(err));
                squared_error += err * err;
                energy += ref * ref;
                assert(sum != 0 || val == 0);
            }
        }
    }
    std::printf(" oracle_queries=%u max_error=%.6g nmse=%.6g\n", checked, double(max_error), squared_error / energy);
    assert(max_error <= tolerance && squared_error <= 2e-5 * energy);
}

void compare(const std::vector<float> & actual, const std::vector<float> & control, size_t count) {
    float max_error = 0;
    double squared_error = 0, energy = 0;
    for (size_t i = 0; i < count; ++i) {
        const float err = std::abs(actual[i] - control[i]);
        max_error = std::max(max_error, err);
        squared_error += double(err) * err;
        energy += double(control[i]) * control[i];
    }
    std::printf(" control_max_error=%.6g control_nmse=%.6g\n", double(max_error), squared_error / energy);
    assert(max_error <= tolerance && squared_error <= 2e-5 * energy);
}

void run(fixture & gpu, const std::string & dir, const std::vector<row> & rows, uint32_t slots, uint32_t depth,
         uint32_t kv_heads, uint32_t splits, bool use_mask, bool timing) {
    const uint32_t queries = uint32_t(rows.size());
    const uint32_t pairs = (queries + 1) / 2;
    const uint32_t heads = kv_heads * ratio;
    const uint32_t out_count = queries * heads * width;
    const uint32_t kv_count = depth * kv_heads * width;
    const uint32_t split_count = queries * heads * (width + 2) * splits;
    uint64_t visits = 0, overlap = 0, original_tiles = 0, dup_tiles = 0, union_tiles = 0;
    row indices(size_t(queries) * slots, invalid);
    for (uint32_t query = 0; query < queries; ++query) {
        const auto & r = rows[query];
        assert(r.size() <= slots && std::is_sorted(r.begin(), r.end()));
        assert(std::adjacent_find(r.begin(), r.end()) == r.end());
        assert(r.empty() || r.back() < depth);
        std::copy(r.begin(), r.end(), indices.begin() + size_t(query) * slots);
        visits += r.size();
        original_tiles += (r.size() + tile - 1) / tile;
        if (query % 2 == 1 || query + 1 == queries) {
            row common;
            const size_t total = r.size() + (query % 2 == 1 ? rows[query - 1].size() : 0);
            if (query % 2 == 1) {
                const auto & prev = rows[query - 1];
                std::set_intersection(prev.begin(), prev.end(), r.begin(), r.end(), std::back_inserter(common));
            }
            overlap += common.size();
            dup_tiles += (total + tile - 1) / tile;
            union_tiles += (total - common.size() + tile - 1) / tile;
        }
    }
    std::printf("queries=%u cells=%u slots=%u kv_heads=%u splits=%u mask=%d visits=%llu overlap=%llu tiles=%llu/%llu/%llu\n",
        queries, depth, slots, kv_heads, splits, use_mask, (unsigned long long) visits, (unsigned long long) overlap,
        (unsigned long long) original_tiles, (unsigned long long) dup_tiles, (unsigned long long) union_tiles);
    std::mt19937 rng(0x515341);
    std::vector<float> q_data(out_count);
    for (auto & x : q_data) { x = float(int(rng() % 129) - 64) / 64; }
    auto generate_kv = [&]() {
        std::vector<q8_block> data(kv_count / 32);
        for (auto & b : data) {
            b.scale_bits = uint16_t(0x2000 + 256 * (rng() % 4));
            for (auto & x : b.qs) { x = int8_t(int(rng() % 255) - 127); }
        }
        return data;
    };
    const auto k_data = generate_kv(), v_data = generate_kv();

    const auto q = gpu.allocate(out_count * sizeof(float));
    const auto k = gpu.allocate(k_data.size() * sizeof(q8_block));
    const auto v = gpu.allocate(v_data.size() * sizeof(q8_block));
    const auto k_half = gpu.allocate(kv_count * sizeof(uint16_t));
    const auto v_half = gpu.allocate(kv_count * sizeof(uint16_t));
    const auto raw = gpu.allocate(indices.size() * sizeof(uint32_t));
    const auto paired = gpu.allocate(size_t(pairs) * (2 * slots + 1) * sizeof(uint32_t));
    const auto dst = gpu.allocate((out_count + 16) * sizeof(float));
    const auto partial = gpu.allocate((splits > 1 ? split_count + 16 : 16) * sizeof(float));
    const auto mask = gpu.allocate(use_mask ? size_t(depth) * queries * sizeof(uint16_t) : 64);
    gpu.upload(q, q_data);
    gpu.upload(k, k_data);
    gpu.upload(v, v_data);
    gpu.upload(raw, indices);
    if (use_mask) {
        const std::array<uint16_t, 8> codes = {0xfc00, 0xb600, 0xb400, 0xb000, 0, 0x3000, 0x3400, 0x3600};
        std::vector<uint16_t> dense(size_t(depth) * queries, codes[0]);
        for (uint32_t query = 0; query < queries; ++query) {
            for (uint32_t cell : rows[query]) {
                dense[size_t(query) * depth + cell] = codes[bias(query, cell) + 4];
            }
        }
        gpu.upload(mask, dense);
    }

    gpu.reset_descriptors();
    const auto merge = gpu.make(dir + "/pair.spv", {&raw, &paired}, 12);
    const char * compare_merge = std::getenv("QSA_COMPARE_MERGE");
    const auto candidate = compare_merge ? gpu.make(compare_merge, {&raw, &paired}, 12) : pipeline{};
    const auto reduce = gpu.make(dir + "/reduce.spv", {&partial, &q, &dst}, 24, {64}, true);
    const auto unpack_k = gpu.make(dir + "/dequant.spv", {&k, &k_half, &raw}, 20);
    const auto unpack_v = gpu.make(dir + "/dequant.spv", {&v, &v_half, &raw}, 20);
    const auto attention = [&](bool fold, bool staged) {
        const uint32_t flags = 2 | 16 | (use_mask ? 0 : 1024);
        const uint32_t type = staged ? f16 : q8_0;
        const uint32_t bytes = staged ? 2 : sizeof(q8_block);
        return gpu.make(dir + (fold ? "/paired.spv" : "/control.spv"),
            {&q, staged ? &k_half : &k, staged ? &v_half : &v, &mask, &q, splits > 1 ? &partial : &dst,
             &q, fold ? &paired : &raw, &q, &q}, sizeof(attn_params),
            {256, 16, tile, width, width, uint32_t(depth % tile != 0), 8, 4, 64, 0, flags, 0,
             type, type, bytes, bytes, 0, fold ? 2u : 1u}, true);
    };
    const auto control_q8 = attention(false, false);
    const auto control_f16 = attention(false, true);
    const auto paired_q8 = attention(true, false);
    const auto paired_f16 = attention(true, true);
    constexpr uint32_t union_f16 = 5, candidate_f16 = 6;
    const std::array<const char *, 7> arms = {"control-q8", "duplicate-q8", "union-q8", "control-f16", "duplicate-f16",
                                               "union-f16", "candidate-f16"};
    const uint32_t arm_count = compare_merge ? arms.size() : arms.size() - 1;
    const auto mode = [](uint32_t arm) { return arm == candidate_f16 ? 2 : arm % 3; };

    const auto build_pairs = [&](uint32_t arm) {
        gpu.dispatch(arm == candidate_f16 ? candidate : merge, std::array<uint32_t, 3>{queries, slots, mode(arm) == 2 ? 1u : 0u}, pairs);
        gpu.compute_barrier();
    };
    const auto unpack = [&]() {
        const std::array<uint32_t, 5> args = {width, kv_heads, depth, 0, kv_count};
        gpu.dispatch(unpack_k, args, (kv_count + 4095) / 4096);
        gpu.dispatch(unpack_v, args, (kv_count + 4095) / 4096);
        gpu.compute_barrier();
    };
    const auto record = [&](uint32_t arm, bool full) {
        const bool fold = mode(arm) != 0;
        const bool staged = arm >= 3;
        const auto & p = fold ? (staged ? paired_f16 : paired_q8) : (staged ? control_f16 : control_q8);
        if (full && staged) { unpack(); }
        gpu.stamp(1);
        if (full && fold) { build_pairs(arm); }
        gpu.stamp(2);
        const uint32_t stride = staged ? width : width * kv_heads / 32;
        const uint32_t head_bytes = staged ? width * depth * 2 : width / 32 * sizeof(q8_block);
        const uint32_t stream_bytes = staged ? width * depth * kv_heads * 2 : uint32_t(k_data.size() * sizeof(q8_block));
        const attn_params args = {fold ? ratio * 2 : ratio, depth, heads, queries, 1, heads, depth,
            kv_heads, 1, kv_heads, 1, queries, 1, 1, width * heads, width * 4, out_count * 4,
            stride, head_bytes, stream_bytes, stride, head_bytes, stream_bytes, scale, 0, 0, heads, 1, 1, ratio, slots, splits};
        gpu.dispatch(p, args, (fold ? pairs : queries) * splits, kv_heads);
        if (splits > 1) {
            gpu.compute_barrier();
            gpu.dispatch(reduce, std::array<uint32_t, 6>{width, heads, queries, 1, splits, 0}, heads, width / 64, queries);
        }
        gpu.stamp(3);
    };
    const auto submit = [&](uint32_t arm, bool full) {
        gpu.begin();
        gpu.command->resetQueryPool(*gpu.timestamps, 0, 4);
        gpu.stamp(0);
        record(arm, full);
        gpu.finish();
    };

    std::vector<float> control;
    std::vector<float> union_output;
    for (uint32_t arm = 0; arm < arm_count; ++arm) {
        gpu.upload(dst, std::vector<float>(out_count + 16, guard));
        if (splits > 1) { gpu.upload(partial, std::vector<float>(split_count + 16, guard)); }
        submit(arm, true);
        const auto got = gpu.read(dst);
        assert(std::all_of(got.begin(), got.begin() + out_count, [](float x) { return std::isfinite(x) && x != guard; }));
        for (size_t i = out_count; i < got.size(); ++i) {
            if (got[i] != guard) { std::fprintf(stderr, "%s output guard %zu: %.9g\n", arms[arm], i - out_count, double(got[i])); }
        }
        assert(std::all_of(got.begin() + out_count, got.end(), [](float x) { return x == guard; }));
        if (splits > 1) {
            const auto temp = gpu.read(partial);
            assert(std::all_of(temp.begin(), temp.begin() + split_count, [](float x) { return std::isfinite(x) && x != guard; }));
            assert(std::all_of(temp.begin() + split_count, temp.end(), [](float x) { return x == guard; }));
        }
        std::printf("%s", arms[arm]);
        oracle(got, q_data, k_data, v_data, rows, kv_heads, use_mask);
        if (arm == 0) { control = got; }
        else { compare(got, control, out_count); }
        if (compare_merge && arm == union_f16) { union_output = got; }
        if (arm == candidate_f16) { assert(got == union_output); }
    }
    if (!timing) { return; }

    const auto report = [&](const char * name, uint32_t arm, std::vector<double> & times) {
        std::printf("%s %s us:", name, arms[arm]);
        for (double t : times) { std::printf(" %.2f", t); }
        std::sort(times.begin(), times.end());
        std::printf(" median=%.2f\n", (times[10] + times[11]) / 2);
    };
    for (bool full : {false, true}) {
        std::array<std::vector<double>, arms.size()> samples, merges;
        for (uint32_t round = 0; round < 26; ++round) {
            for (uint32_t i = 0; i < arm_count; ++i) {
                const uint32_t arm = round % 2 == 0 ? i : arm_count - 1 - i;
                if (!full && mode(arm) != 0) {
                    gpu.begin();
                    build_pairs(arm);
                    gpu.finish();
                }
                submit(arm, full);
                if (round >= 4) {
                    samples[arm].push_back(gpu.elapsed(full ? 0 : 2, 3));
                    if (full && mode(arm) != 0) { merges[arm].push_back(gpu.elapsed(1, 2)); }
                }
            }
        }
        for (uint32_t arm = 0; arm < arm_count; ++arm) {
            report(full ? "full" : "attention", arm, samples[arm]);
            if (!merges[arm].empty()) { report("merge", arm, merges[arm]); }
        }
    }
    std::printf("scratch bytes: F16 history=%zu merge=%zu reducer=%zu\n", k_half.bytes + v_half.bytes,
                paired.bytes, splits > 1 ? split_count * sizeof(float) : 0);
}

int replay(fixture & gpu, const std::string & dir, const char * path, uint32_t splits) {
    std::ifstream input(path, std::ios::binary);
    std::string header, version, trailing;
    uint32_t layer, queries, slots, depth, kv_heads;
    std::getline(input, header);
    std::istringstream fields(header);
    if (!(fields >> version >> layer >> queries >> slots >> depth >> kv_heads) || fields >> trailing ||
            version != "QSA_ROWS_V1" || queries == 0 || queries > 1024 || slots == 0 || slots > 2051 ||
            depth == 0 || depth > 176128 || kv_heads == 0 || kv_heads > 4 || splits == 0 || splits > 8) {
        std::fprintf(stderr, "Invalid captured row header or split count.\n");
        return 2;
    }
    std::vector<row> rows(queries);
    for (auto & r : rows) {
        bool padded = false;
        for (uint32_t slot = 0; slot < slots; ++slot) {
            uint8_t bytes[4];
            if (!input.read(reinterpret_cast<char *>(bytes), sizeof(bytes))) {
                std::fprintf(stderr, "Truncated captured rows.\n");
                return 2;
            }
            const uint32_t cell = bytes[0] | uint32_t(bytes[1]) << 8 | uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
            if (cell == invalid) {
                padded = true;
            } else if (padded || cell >= depth || (!r.empty() && cell <= r.back())) {
                std::fprintf(stderr, "Invalid cell or padding in captured rows.\n");
                return 2;
            } else {
                r.push_back(cell);
            }
        }
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        std::fprintf(stderr, "Unexpected data after captured rows.\n");
        return 2;
    }
    std::printf("layer=%u\n", layer);
    run(gpu, dir, rows, slots, depth, kv_heads, splits, false, true);
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 6) {
        std::fprintf(stderr, "Usage: %s SHADER_DIR DEVICE edge|deep|replay [ROWS SPLITS]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1], mode = argv[3];
    fixture gpu(std::stoul(argv[2]));
    if (mode == "edge" && argc == 4) {
        for (const uint32_t splits : {1u, 3u, 7u}) {
            for (bool mask : {false, true}) {
                run(gpu, dir, edge_queries(), 133, 640, 2, splits, mask, false);
            }
        }
    } else if (mode == "deep" && argc == 4) {
        run(gpu, dir, deep_queries(131072, 512, 266), 2051, 131072, 2, 1, false, true);
    } else if (mode == "replay" && argc == 6) {
        char * end;
        const unsigned long splits = std::strtoul(argv[5], &end, 10);
        if (*end || splits == 0 || splits > 8) {
            return 1;
        }
        return replay(gpu, dir, argv[4], uint32_t(splits));
    } else {
        return 1;
    }
}
