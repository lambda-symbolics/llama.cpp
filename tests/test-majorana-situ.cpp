#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;

float f32(uint32_t bits) {
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

struct fusion_stats {
    void * info;
    int (*get)(void *, const char **, uint64_t *, int);
    void (*reset)(void *);

    explicit fusion_stats(ggml_backend_t vk) {
        auto * dev = ggml_backend_get_device(vk);
        auto * reg = ggml_backend_dev_backend_reg(dev);
        const auto proc = [&](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
        auto info_fn = reinterpret_cast<void * (*)(ggml_backend_dev_t)>(proc("ggml_backend_fusion_get"));
        auto init_fn = reinterpret_cast<void (*)(void *)>(proc("ggml_backend_fusion_stats_init"));
        get = reinterpret_cast<decltype(get)>(proc("ggml_backend_fusion_stats_get"));
        reset = reinterpret_cast<decltype(reset)>(proc("ggml_backend_fusion_stats_reset"));
        GGML_ASSERT(info_fn && init_fn && get && reset);
        info = info_fn(dev);
        GGML_ASSERT(info);
        init_fn(info);
    }

    uint64_t situ() const {
        const int n = get(info, nullptr, nullptr, 0);
        if (n == 0) {
            return 0;
        }
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        GGML_ASSERT(get(info, labels.data(), counts.data(), n) == n);
        for (int i = 0; i < n; ++i) {
            if (std::strcmp(labels[i], "MAJORANA_SITU") == 0) {
                return counts[i];
            }
        }
        return 0;
    }
};

void test(ggml_backend_t vk, ggml_backend_t cpu, const fusion_stats & stats, FILE * output,
          int width, int experts, int tokens, bool wrong_offset, bool escape, bool edges, bool timing, bool fused) {
    auto * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * width, experts, tokens);
    ggml_set_input(input);
    // Produce the packed tensor on the GPU so the fixture exercises the producer barrier.
    auto * packed = ggml_cont(ctx, input);
    const auto view = [&](size_t offset) {
        return ggml_view_3d(ctx, packed, width, experts, tokens, packed->nb[1], packed->nb[2], offset);
    };
    auto * gate = view(0);
    auto * up = view((width - int(wrong_offset)) * sizeof(float));
    auto * g0 = ggml_scale(ctx, gate, f32(0x3e800000));
    auto * s = ggml_sigmoid(ctx, gate);
    auto * u0 = ggml_scale(ctx, up, f32(0x3d23d70a));
    auto * g1 = ggml_tanh(ctx, g0);
    auto * u1 = ggml_tanh(ctx, u0);
    auto * g2 = ggml_scale(ctx, g1, f32(0x40800000));
    auto * u2 = ggml_scale(ctx, u1, f32(0x41c80000));
    auto * act = ggml_mul(ctx, g2, s);
    auto * result = ggml_mul(ctx, act, u2);
    auto * downstream = ggml_scale(ctx, result, -0.5f);
    ggml_set_output(result);
    ggml_set_output(downstream);
    for (auto * t : {gate, up, g0, s, u0, g1, u1, g2, u2, act, result, downstream}) {
        ggml_build_forward_expand(graph, t);
    }
    ggml_tensor * escaped = nullptr;
    if (escape) {
        escaped = ggml_scale(ctx, g1, -2.0f);
        ggml_set_output(escaped);
        ggml_build_forward_expand(graph, escaped);
    }

    ggml_backend_t backends[] = {vk, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), vk);
    }
    ggml_backend_sched_set_tensor_backend(sched, input, vk);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    for (auto * t : {input, packed, gate, up, g0, s, u0, g1, u1, g2, u2, act, result, downstream}) {
        GGML_ASSERT(ggml_backend_buffer_get_type(t->buffer) == ggml_backend_get_default_buffer_type(vk));
    }

    std::vector<uint32_t> input_bits(ggml_nelements(input));
    std::mt19937 rng(0x125a);
    for (uint32_t & bits : input_bits) {
        const float value = float(int(rng() % 32769) - 16384) * (1.0f / 1024.0f);
        std::memcpy(&bits, &value, sizeof(bits));
    }
    if (edges) {
        constexpr std::array<uint32_t, 24> values = {
            0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
            0x33000000, 0xb3000000, 0x3f800000, 0xbf800000, 0x41800000, 0xc1800000,
            0x42ae0000, 0xc2ae0000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
            0x7fc00000, 0xffc00001, 0x7f800001, 0xff800001,
        };
        GGML_ASSERT(size_t(width) * experts * tokens >= values.size() * values.size());
        for (size_t i = 0; i < values.size() * values.size(); ++i) {
            const size_t addr = (i / width) * (2 * width) + i % width;
            input_bits[addr] = values[i / values.size()];
            input_bits[addr + width] = values[i % values.size()];
        }
    }
    ggml_backend_tensor_set(input, input_bits.data(), 0, ggml_nbytes(input));

    stats.reset(stats.info);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    const uint64_t count = stats.situ();
    std::printf("width=%d experts=%d tokens=%d wrong_offset=%d escape=%d edges=%d dispatches=%" PRIu64 "\n",
                width, experts, tokens, wrong_offset, escape, edges, count);
    std::fflush(stdout);
    GGML_ASSERT(count == uint64_t(fused && !wrong_offset && !escape));
    if (output) {
        std::vector<uint32_t> bits(ggml_nelements(result));
        for (auto * t : {result, downstream, escaped}) {
            if (t) {
                ggml_backend_tensor_get(t, bits.data(), 0, ggml_nbytes(t));
                GGML_ASSERT(std::fwrite(bits.data(), sizeof(uint32_t), bits.size(), output) == bits.size());
            }
        }
    }
    if (timing) {
        std::array<double, 11> times;
        for (int i = -3; i < int(times.size()); ++i) {
            const auto start = clock_type::now();
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
            if (i >= 0) {
                times[i] = std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
            }
        }
        std::sort(times.begin(), times.end());
        std::printf("median_ms=%.6f samples=%zu\n", times[times.size() / 2], times.size());
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 4);
    GGML_ASSERT(std::strcmp(argv[1], "0") == 0 || std::strcmp(argv[1], "1") == 0);
    const bool fused = argv[1][0] == '1';
    const bool timing = std::strcmp(argv[2], "time") == 0;
    GGML_ASSERT(timing || std::strcmp(argv[2], "check") == 0);
    auto * vk = ggml_backend_vk_init(0);
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(vk && cpu && ggml_backend_vk_get_device_count() == 1);
    const fusion_stats stats(vk);
    if (timing) {
        test(vk, cpu, stats, nullptr, 1152, 8, 1024, false, false, false, true, fused);
    } else {
        FILE * output = std::fopen(argv[3], "wb");
        GGML_ASSERT(output);
        test(vk, cpu, stats, output, 137, 3, 5, false, false, true, false, fused);
        test(vk, cpu, stats, output, 1152, 8, 1024, false, false, true, false, fused);
        test(vk, cpu, stats, output, 137, 3, 5, true, false, false, false, fused);
        test(vk, cpu, stats, output, 137, 3, 5, false, true, false, false, fused);
        GGML_ASSERT(std::fclose(output) == 0);
    }
    ggml_backend_free(cpu);
    ggml_backend_free(vk);
}
