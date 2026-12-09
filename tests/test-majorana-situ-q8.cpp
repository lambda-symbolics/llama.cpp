#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct fusion_stats {
    void * info;
    int (*get)(void *, const char **, uint64_t *, int);
    void (*reset)(void *);

    explicit fusion_stats(ggml_backend_t backend) {
        auto * dev = ggml_backend_get_device(backend);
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

    uint64_t count(const char * name) const {
        const int n = get(info, nullptr, nullptr, 0);
        if (n == 0) {
            return 0;
        }
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        GGML_ASSERT(get(info, labels.data(), counts.data(), n) == n);
        for (int i = 0; i < n; ++i) {
            if (std::strcmp(labels[i], name) == 0) {
                return counts[i];
            }
        }
        return 0;
    }
};

void run(ggml_backend_t vk, const fusion_stats * stats, int tokens, bool escape, int repeats, FILE * output) {
    constexpr int width = 1152, embedding = 2304, experts = 128, used = 8;
    auto * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * width, used, tokens);
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, width, embedding, experts);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
    ggml_set_input(input);
    ggml_set_input(weights);
    ggml_set_input(ids);
    auto * packed = ggml_cont(ctx, input);
    const auto view = [&](size_t offset) {
        return ggml_view_3d(ctx, packed, width, used, tokens, packed->nb[1], packed->nb[2], offset);
    };
    auto * gate = view(0);
    auto * up = view(width * sizeof(float));
    auto * g0 = ggml_scale(ctx, gate, 0.25f);
    auto * s = ggml_sigmoid(ctx, gate);
    auto * u0 = ggml_scale(ctx, up, 0.04f);
    auto * g1 = ggml_tanh(ctx, g0);
    auto * u1 = ggml_tanh(ctx, u0);
    auto * g2 = ggml_scale(ctx, g1, 4.0f);
    auto * u2 = ggml_scale(ctx, u1, 25.0f);
    auto * mul = ggml_mul(ctx, g2, s);
    auto * act = ggml_mul(ctx, mul, u2);
    auto * down = ggml_mul_mat_id(ctx, weights, act, ids);
    ggml_set_output(down);
    for (auto * node : {gate, up, g0, s, u0, g1, u1, g2, u2, mul, act, down}) {
        ggml_build_forward_expand(graph, node);
    }
    auto * other = escape ? ggml_scale(ctx, act, -0.5f) : nullptr;
    if (other) {
        ggml_set_output(other);
        ggml_build_forward_expand(graph, other);
    }
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    GGML_ASSERT(cpu);
    ggml_backend_t backends[] = {vk, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);
    GGML_ASSERT(sched);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), vk);
    }
    for (auto * t : {input, ids, weights}) {
        ggml_backend_sched_set_tensor_backend(sched, t, vk);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    for (auto * t : {packed, weights, ids, act, down}) {
        GGML_ASSERT(ggml_backend_buffer_get_type(t->buffer) == ggml_backend_get_default_buffer_type(vk));
    }
    std::mt19937 rng(0x125a);
    {
        std::vector<float> vals(ggml_nelements(input));
        for (auto & v : vals) {
            v = float(int(rng() % 32769) - 16384) / 1024.0f;
        }
        ggml_backend_tensor_set(input, vals.data(), 0, ggml_nbytes(input));
    }
    {
        std::vector<uint8_t> vals(ggml_nbytes(weights));
        const size_t block = ggml_type_size(GGML_TYPE_Q4_0);
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.0625f);
        GGML_ASSERT(block == 18 && ggml_blck_size(GGML_TYPE_Q4_0) == 32);
        for (size_t i = 0; i < vals.size(); i += block) {
            std::memcpy(vals.data() + i, &scale, sizeof(scale));
            for (size_t j = sizeof(scale); j < block; ++j) {
                vals[i + j] = uint8_t(rng());
            }
        }
        ggml_backend_tensor_set(weights, vals.data(), 0, vals.size());
    }
    std::vector<int32_t> routes(used * tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < used; ++j) {
            routes[t * used + j] = (t + 17 * j) % experts;
        }
    }
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    if (stats) {
        stats->reset(stats->info);
    }
    const int warmup = repeats ? 3 : 0;
    std::vector<double> timings;
    for (int i = 0; i < warmup + std::max(1, repeats); ++i) {
        const auto start = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        if (repeats && i >= warmup) {
            timings.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
    if (stats) {
        std::printf("tokens=%d escape=%d situ=%llu fused=%llu\n", tokens, escape,
            (unsigned long long) stats->count("MAJORANA_SITU"), (unsigned long long) stats->count("MAJORANA_SITU_Q8_1"));
    }
    if (!timings.empty()) {
        std::sort(timings.begin(), timings.end());
        std::printf("tokens=%d median_ms=%.6f samples=%zu\n", tokens, timings[timings.size() / 2], timings.size());
    }
    if (output) {
        for (auto * t : {down, other}) {
            if (!t) {
                continue;
            }
            std::vector<float> vals(ggml_nelements(t));
            ggml_backend_tensor_get(t, vals.data(), 0, ggml_nbytes(t));
            GGML_ASSERT(std::all_of(vals.begin(), vals.end(), [](float v) { return std::isfinite(v); }));
            GGML_ASSERT(std::any_of(vals.begin(), vals.end(), [](float v) { return v != 0.0f; }));
            GGML_ASSERT(std::fwrite(vals.data(), sizeof(float), vals.size(), output) == vals.size());
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2 || argc == 3);
    ggml_backend_load_all();
    auto vk = ggml_backend_init_by_name(argv[1], nullptr);
    GGML_ASSERT(vk);
    if (argc == 3) {
        FILE * output = std::fopen(argv[2], "wb");
        GGML_ASSERT(output);
        const fusion_stats stats(vk);
        run(vk, &stats, 1024, false, 0, output);
        run(vk, &stats, 1024, true, 0, output);
        run(vk, &stats, 256, false, 0, output);
        GGML_ASSERT(std::fclose(output) == 0);
    } else {
        run(vk, nullptr, 1024, false, 17, nullptr);
    }
    ggml_backend_free(vk);
}
