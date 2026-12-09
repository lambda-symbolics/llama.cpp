#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int k = 16;
constexpr int heads = 24;
constexpr int tokens = 1024;

enum class graph_order { sink_first, bias_first };
enum class check_kind { normal, escape, wrong_shape, strided_sink };

struct fusion_stats {
    void * info = nullptr;
    int (*get)(void *, const char **, uint64_t *, int) = nullptr;
    void (*reset)(void *) = nullptr;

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

    uint64_t count() const {
        const int n = get(info, nullptr, nullptr, 0);
        if (n == 0) {
            return 0;
        }
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        GGML_ASSERT(get(info, labels.data(), counts.data(), n) == n);
        for (int i = 0; i < n; ++i) {
            if (std::strcmp(labels[i], "MAJORANA_BIAS_SUB") == 0) {
                return counts[i];
            }
        }
        return 0;
    }
};

void compare(FILE * write, FILE * read, const std::vector<float> & actual) {
    if (write) {
        GGML_ASSERT(std::fwrite(actual.data(), sizeof(float), actual.size(), write) == actual.size());
    }
    if (read) {
        std::array<float, 4096> expected;
        for (size_t i = 0; i < actual.size(); i += expected.size()) {
            const size_t n = std::min(actual.size() - i, expected.size());
            GGML_ASSERT(std::fread(expected.data(), sizeof(float), n, read) == n);
            GGML_ASSERT(std::memcmp(expected.data(), actual.data() + i, n * sizeof(float)) == 0);
        }
    }
}

void test(ggml_backend_t backend, ggml_backend_t cpu, graph_order order, check_kind kind, bool time,
        FILE * write, FILE * read, const fusion_stats * stats) {
    constexpr int graph_size = 64;
    const int bins = kind == check_kind::wrong_shape ? 1024 : 1025;
    const bool strided = kind == check_kind::strided_sink;
    auto * ctx = ggml_init({graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, graph_size, false);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, bins - 1);
    auto * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, heads, tokens);
    auto * sink_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, heads);
    auto * sink_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    auto * mm = ggml_mul_mat(ctx, ggml_pad(ctx, weights, 0, 1, 0, 0), query);
    auto * sink_mm = ggml_mul_mat(ctx, sink_weights, sink_input);
    auto * strided_input = strided ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * heads * tokens) : nullptr;
    auto * sinks = strided ? ggml_view_3d(ctx, strided_input, 1, heads, tokens, 2 * sizeof(float),
            2 * heads * sizeof(float), 0) : ggml_reshape_3d(ctx, sink_mm, 1, heads, tokens);
    auto * bias = ggml_sub(ctx, mm, sinks);
    auto * consumed = time ? nullptr : ggml_scale(ctx, bias, -0.5f);
    ggml_set_output(bias);
    if (consumed) {
        ggml_set_output(consumed);
    }
    if (kind == check_kind::escape) {
        ggml_set_output(mm);
    }
    if (order == graph_order::sink_first && !strided) {
        ggml_build_forward_expand(graph, sinks);
    }
    ggml_build_forward_expand(graph, consumed ? consumed : bias);

    ggml_backend_t backends[] = {backend, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2, graph_size, false, false);
    for (auto * input : {weights, query, strided ? strided_input : sink_weights, strided ? strided_input : sink_input}) {
        ggml_set_input(input);
        ggml_backend_sched_set_tensor_backend(sched, input, backend);
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        GGML_ASSERT(ggml_backend_supports_op(backend, node));
        ggml_backend_sched_set_tensor_backend(sched, node, backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched) == 1);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(graph, i)) == backend);
    }

    std::mt19937 rng(0x84b9);
    const auto sample = [&]() { return float(int(rng() % 16385) - 8192) * (1.0f / 8192.0f); };
    std::vector<float> a(ggml_nelements(weights)), b(ggml_nelements(query));
    std::vector<float> sw(ggml_nelements(sink_weights)), si(ggml_nelements(sink_input));
    std::vector<float> sink_values(heads * tokens);
    std::generate(a.begin(), a.end(), sample);
    std::generate(b.begin(), b.end(), sample);
    for (int h = 0; h < heads; ++h) {
        sw[h * k] = float(h + 1) / 32.0f;
    }
    for (int t = 0; t < tokens; ++t) {
        si[t * k] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(sample()));
        for (int h = 0; h < heads; ++h) {
            sink_values[t * heads + h] = sw[h * k] * si[t * k];
        }
    }
    const auto upload = [&](ggml_tensor * tensor, const std::vector<float> & data) {
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    };
    upload(weights, a);
    upload(query, b);
    if (strided) {
        std::vector<float> data(2 * sink_values.size(), 7.0f);
        for (size_t i = 0; i < sink_values.size(); ++i) {
            data[2 * i] = sink_values[i];
        }
        upload(strided_input, data);
    } else {
        upload(sink_weights, sw);
        upload(sink_input, si);
    }

    if (stats) {
        stats->reset(stats->info);
    }
    const auto compute = [&]() { GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS); };
    compute();
    const char * order_name = order == graph_order::sink_first ? "sink-first" : "bias-first";
    if (time) {
        using clock = std::chrono::steady_clock;
        for (int i = 0; i < 4; ++i) {
            compute();
        }
        std::array<double, 21> times;
        for (auto & ms : times) {
            const auto start = clock::now();
            compute();
            ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        std::printf("order=%s median_ms=%.6f samples=%zu\n", order_name, times[times.size() / 2], times.size());
    } else {
        const auto count = stats ? stats->count() : 0;
        GGML_ASSERT(count == uint64_t(read && kind == check_kind::normal));
        std::vector<float> output(ggml_nelements(bias));
        const auto download = [&](const ggml_tensor * tensor, std::vector<float> & data) {
            ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
        };
        download(bias, output);
        const auto half = [&](float x) { return backend == cpu ? x : ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); };
        double max_abs = 0;
        for (const int t : {0, 1, 31, 127, 511, 1022, 1023}) {
            for (int h = 0; h < heads; ++h) {
                const int row = h + heads * t;
                for (const int bin : {0, 1, 15, 16, 31, 32, 63, 64, 511, bins - 3, bins - 2, bins - 1}) {
                    double sum = 0;
                    if (bin != bins - 1) {
                        for (int d = 0; d < k; ++d) {
                            sum += double(half(a[bin * k + d])) * half(b[row * k + d]);
                        }
                    }
                    const double error = std::abs(output[row * bins + bin] - (float(sum) - sink_values[row]));
                    GGML_ASSERT(error <= 0.000004);
                    max_abs = std::max(max_abs, error);
                }
            }
        }
        compare(write, read, output);
        std::vector<float> next(output.size());
        download(consumed, next);
        for (size_t i = 0; i < output.size(); ++i) {
            GGML_ASSERT(std::isfinite(output[i]) && next[i] == -0.5f * output[i]);
        }
        compare(write, read, next);
        size_t checked = 2 * output.size();
        if (kind == check_kind::escape) {
            download(mm, next);
            compare(write, read, next);
            checked += next.size();
        }
        std::printf("order=%s case=%d max_abs=%.9g values=%zu dispatches=%llu\n",
                order_name, int(kind), max_abs, checked, (unsigned long long) count);
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}
}

int main(int argc, char ** argv) {
    const bool time = argc == 3 && std::strcmp(argv[2], "time") == 0;
    const bool write = argc == 4 && std::strcmp(argv[2], "write") == 0;
    const bool read = argc == 4 && std::strcmp(argv[2], "compare") == 0;
    if (argc != 1 && !time && !write && !read) {
        std::fprintf(stderr, "Usage: %s [Vulkan0 time | Vulkan0 write FILE | Vulkan0 compare FILE]\n", argv[0]);
        return 2;
    }
    FILE * out = write ? std::fopen(argv[3], "wb") : nullptr;
    FILE * in = read ? std::fopen(argv[3], "rb") : nullptr;
    GGML_ASSERT(!write || out);
    GGML_ASSERT(!read || in);
    ggml_backend_load_all();
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * backend = argc > 1 ? ggml_backend_init_by_name(argv[1], nullptr) : cpu;
    GGML_ASSERT(backend);
    std::vector<fusion_stats> stats;
    if (write || read) {
        stats.emplace_back(backend);
    }
    for (const auto order : {graph_order::sink_first, graph_order::bias_first}) {
        test(backend, cpu, order, check_kind::normal, time, out, in, stats.empty() ? nullptr : &stats.front());
    }
    if (write || read) {
        for (const auto kind : {check_kind::escape, check_kind::wrong_shape, check_kind::strided_sink}) {
            test(backend, cpu, graph_order::bias_first, kind, false, out, in, &stats.front());
        }
    }
    if (out) {
        GGML_ASSERT(std::fclose(out) == 0);
    }
    if (in) {
        GGML_ASSERT(std::fgetc(in) == EOF && std::feof(in));
        GGML_ASSERT(std::fclose(in) == 0);
    }
    if (backend != cpu) {
        ggml_backend_free(backend);
    }
    ggml_backend_free(cpu);
}
