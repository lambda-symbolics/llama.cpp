#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
struct shape {
    int embedding;
    int depth;
    int queries;
    int tokens;
};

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

    uint64_t dispatches() const {
        const int n = get(info, nullptr, nullptr, 0);
        if (n == 0) {
            return 0;
        }
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        GGML_ASSERT(get(info, labels.data(), counts.data(), n) == n);
        for (int i = 0; i < n; ++i) {
            if (std::strcmp(labels[i], "MAJORANA_DEPTH_MIX") == 0) {
                return counts[i];
            }
        }
        return 0;
    }
};

void compare(FILE * baseline, FILE * compare_to, const std::vector<float> & actual, double tolerance, double & max_diff) {
    if (baseline) {
        GGML_ASSERT(std::fwrite(actual.data(), sizeof(float), actual.size(), baseline) == actual.size());
    }
    if (compare_to) {
        std::vector<float> expected(actual.size());
        GGML_ASSERT(std::fread(expected.data(), sizeof(float), expected.size(), compare_to) == expected.size());
        if (tolerance == 0.0) {
            GGML_ASSERT(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0);
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            const double diff = std::abs(double(actual[i]) - expected[i]);
            GGML_ASSERT(std::isfinite(expected[i]) && diff <= tolerance);
            max_diff = std::max(max_diff, diff);
        }
    }
}

void test(ggml_backend_t backend, ggml_backend_t cpu, shape s, bool exact, bool escape,
        FILE * baseline, FILE * compare_to, const fusion_stats * stats, bool timing) {
    constexpr int graph_size = 64;
    auto * ctx = ggml_init({graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, graph_size, false);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.embedding, s.depth, s.tokens);
    auto * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.embedding, s.queries);
    ggml_set_input(input);
    ggml_set_input(query);

    auto * states = ggml_scale(ctx, input, 0.5f);
    auto * queries = s.tokens == 1 ? query : ggml_repeat(ctx, query,
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.embedding, s.queries, s.tokens));
    auto * logits = ggml_mul_mat(ctx, states, queries);
    auto * scores = ggml_soft_max_ext(ctx, logits, nullptr, 1.0f / std::sqrt(float(s.embedding)), 0.0f);
    auto * transposed = ggml_cont(ctx, ggml_transpose(ctx, states));
    auto * mixed = ggml_mul_mat(ctx, scores, transposed);
    GGML_ASSERT(mixed->ne[0] == s.queries && mixed->ne[1] == s.embedding && mixed->ne[2] == s.tokens &&
            mixed->ne[3] == 1 && ggml_is_contiguous(mixed));
    auto * selected = s.queries == 1 ? ggml_reshape_2d(ctx, mixed, s.embedding, s.tokens) :
            ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, mixed, 1, s.embedding, s.tokens,
                    mixed->nb[1], mixed->nb[2], (s.queries - 1) * mixed->nb[0])), s.embedding, s.tokens);
    auto * downstream = ggml_scale(ctx, selected, -0.5f);
    for (auto * output : {scores, mixed, downstream}) {
        ggml_set_output(output);
    }
    ggml_build_forward_expand(graph, downstream);
    if (escape) {
        ggml_set_output(transposed);
    }

    ggml_backend_t backends[] = {backend, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2, graph_size, false, false);
    for (auto * t : {input, query}) {
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * t = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, t)) {
            GGML_ABORT("%s does not support %s in %dx%dx%dx%d depth mixing", ggml_backend_name(backend),
                    ggml_op_name(t->op), s.embedding, s.depth, s.queries, s.tokens);
        }
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched) == 1);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(graph, i)) == backend);
    }

    std::vector<float> state_values(ggml_nelements(input));
    std::vector<float> query_values(ggml_nelements(query));
    std::mt19937 rng(0xb27d);
    const auto sample = [&]() { return float(int(rng() % 8193) - 4096) * (1.0f / 1024.0f); };
    std::generate(state_values.begin(), state_values.end(), sample);
    if (!exact) {
        std::generate(query_values.begin(), query_values.end(), sample);
    }
    ggml_backend_tensor_set(input, state_values.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(query, query_values.data(), 0, ggml_nbytes(query));
    if (stats) {
        stats->reset(stats->info);
    }
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    const uint64_t count = stats ? stats->dispatches() : 0;
    const bool eligible = !escape && s.embedding >= 128 && s.depth >= 2 && s.depth <= 5 && s.tokens >= 2;
    GGML_ASSERT(count == uint64_t(compare_to && eligible));
    if (timing) {
        using clock = std::chrono::steady_clock;
        for (int i = 0; i < 3; ++i) {
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        }
        std::array<double, 11> times;
        for (auto & ms : times) {
            const auto start = clock::now();
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
            ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        std::printf("embedding=%d depth=%d queries=%d tokens=%d median_ms=%.6f samples=%zu\n",
                s.embedding, s.depth, s.queries, s.tokens, times[times.size() / 2], times.size());
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return;
    }

    std::vector<float> weights(ggml_nelements(scores));
    std::vector<float> output(ggml_nelements(mixed));
    std::vector<float> consumed(ggml_nelements(downstream));
    ggml_backend_tensor_get(scores, weights.data(), 0, ggml_nbytes(scores));
    ggml_backend_tensor_get(mixed, output.data(), 0, ggml_nbytes(mixed));
    ggml_backend_tensor_get(downstream, consumed.data(), 0, ggml_nbytes(downstream));

    double max_error = 0;
    double max_half_error = 0;
    const auto half = [](float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); };
    for (int t = 0; t < s.tokens; ++t) {
        for (int q = 0; q < s.queries; ++q) {
            const float * row = weights.data() + s.depth * (q + s.queries * t);
            double sum = 0;
            for (int d = 0; d < s.depth; ++d) {
                GGML_ASSERT(std::isfinite(row[d]) && row[d] >= 0.0f && row[d] <= 1.0f);
                GGML_ASSERT(!exact || row[d] == 1.0f / s.depth);
                sum += row[d];
            }
            GGML_ASSERT(std::abs(sum - 1.0) <= 1e-6);
            for (int e = 0; e < s.embedding; ++e) {
                double ref = 0, half_ref = 0;
                for (int d = 0; d < s.depth; ++d) {
                    const float state = 0.5f * state_values[e + s.embedding * (d + s.depth * t)];
                    ref += double(row[d]) * state;
                    half_ref += double(half(row[d])) * half(state);
                }
                const float value = output[q + s.queries * (e + s.embedding * t)];
                GGML_ASSERT(std::isfinite(value));
                const double error = std::abs(value - ref);
                max_half_error = std::max(max_half_error, std::abs(value - half_ref));
                max_error = std::max(max_error, error);
                if (q == s.queries - 1) {
                    GGML_ASSERT(consumed[e + s.embedding * t] == -0.5f * value);
                }
            }
        }
    }
    // Batched CM1 rounds the operands to F16 before accumulating in F32.
    const bool rounded = backend != cpu && s.tokens >= 2;
    const double oracle_error = rounded ? max_half_error : max_error;
    const double oracle_bound = exact && !rounded ? 0.0 : 2e-6;
    if (oracle_error > oracle_bound) {
        GGML_ABORT("%dx%dx%dx%d depth mix error %.9g exceeds %.9g", s.embedding, s.depth, s.queries, s.tokens,
                oracle_error, oracle_bound);
    }
    double max_diff = 0;
    compare(baseline, compare_to, weights, 0.0, max_diff);
    const double tolerance = eligible ? 2e-6 : 0.0;
    compare(baseline, compare_to, output, tolerance, max_diff);
    compare(baseline, compare_to, consumed, tolerance, max_diff);
    if (escape) {
        std::vector<float> copied(ggml_nelements(transposed));
        ggml_backend_tensor_get(transposed, copied.data(), 0, ggml_nbytes(transposed));
        for (int t = 0; t < s.tokens; ++t) {
            for (int e = 0; e < s.embedding; ++e) {
                for (int d = 0; d < s.depth; ++d) {
                    GGML_ASSERT(copied[d + s.depth * (e + s.embedding * t)] ==
                            0.5f * state_values[e + s.embedding * (d + s.depth * t)]);
                }
            }
        }
        compare(baseline, compare_to, copied, 0.0, max_diff);
    }
    std::printf("embedding=%d depth=%d queries=%d tokens=%d exact=%d escape=%d outputs=%zu "
                "max_abs=%.9g max_diff=%.9g dispatches=%" PRIu64 " native_abs=%.9g\n",
            s.embedding, s.depth, s.queries, s.tokens, exact, escape, output.size(), oracle_error, max_diff, count, max_error);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}
}

int main(int argc, char ** argv) {
    const bool time = argc == 3 && std::strcmp(argv[2], "time") == 0;
    const bool write = argc == 4 && std::strcmp(argv[2], "write") == 0;
    const bool check = argc == 4 && std::strcmp(argv[2], "compare") == 0;
    if (argc != 1 && !time && !write && !check) {
        std::fprintf(stderr, "Usage: %s [Vulkan0 time | Vulkan0 write FILE | Vulkan0 compare FILE]\n", argv[0]);
        return 2;
    }
    FILE * baseline = write ? std::fopen(argv[3], "wb") : nullptr;
    FILE * compare_to = check ? std::fopen(argv[3], "rb") : nullptr;
    GGML_ASSERT(!write || baseline);
    GGML_ASSERT(!check || compare_to);
    ggml_backend_load_all();
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    auto * backend = argc > 1 ? ggml_backend_init_by_name(argv[1], nullptr) : cpu;
    GGML_ASSERT(backend);
    std::vector<fusion_stats> stats;
    if (write || check) {
        stats.emplace_back(backend);
    }
    const auto run = [&](shape s, bool exact, bool escape = false) {
        test(backend, cpu, s, exact, escape, baseline, compare_to, stats.empty() ? nullptr : &stats.front(), time);
    };
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (!time) {
        for (const shape s : std::array<shape, 4>{{{137, 2, 1, 1}, {137, 4, 3, 5}, {2304, 2, 1, 67}, {2304, 4, 3, 67}}}) {
            run(s, true);
        }
        run({2304, 1, 1, 1}, true);
        run({2304, 6, 3, 67}, false);
        run({2304, 4, 3, 67}, false, true);
    }
    for (int depth = 2; depth <= 5; ++depth) {
        for (int queries : {1, 3}) {
            run({2304, depth, queries, 1024}, false);
        }
    }
    if (baseline) {
        GGML_ASSERT(std::fclose(baseline) == 0);
    }
    if (compare_to) {
        GGML_ASSERT(std::fgetc(compare_to) == EOF && std::feof(compare_to));
        GGML_ASSERT(std::fclose(compare_to) == 0);
    }
    if (backend != cpu) {
        ggml_backend_free(backend);
    }
    ggml_backend_free(cpu);
}
