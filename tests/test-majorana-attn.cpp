#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
constexpr int width = 128;
constexpr int heads = 24;
constexpr int kv_heads = 8;
constexpr int bins = 1025;

struct test_case {
    int kv;
    int queries;
    int padding;
    bool edge;
    ggml_prec prec;
};

struct inputs {
    std::vector<float> q, bias, sinks;
    std::vector<ggml_fp16_t> mask;
    std::vector<int32_t> indices;
    std::vector<uint8_t> k, v;

    explicit inputs(test_case c) {
        std::mt19937 rng(0x1b1a);
        auto fill = [&](std::vector<float> & dst, float scale) {
            for (float & v : dst) {
                v = float(int(rng() % 129) - 64) * (scale / 64.0f);
            }
        };
        q.resize(width * heads * c.queries);
        bias.resize(bins * heads * c.queries);
        sinks.resize(heads);
        fill(q, 1.0f);
        fill(bias, 3.0f);
        if (c.edge) {
            fill(sinks, 4.0f);
        }

        const size_t rows = size_t(kv_heads) * c.kv;
        std::vector<float> floats(rows * width);
        k.resize(rows * ggml_row_size(GGML_TYPE_Q8_0, width));
        v.resize(rows * ggml_row_size(GGML_TYPE_Q4_0, width));
        fill(floats, 1.0f);
        GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, floats.data(), k.data(), 0, rows, width, nullptr) == k.size());
        fill(floats, 1.0f);
        GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q4_0, floats.data(), v.data(), 0, rows, width, nullptr) == v.size());

        mask.resize(size_t(c.kv) * c.queries);
        indices.resize(mask.size());
        const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (int t = 0; t < c.queries; ++t) {
            const int pos = c.kv - c.padding - c.queries + t;
            for (int col = 0; col < c.kv; ++col) {
                const size_t i = size_t(t) * c.kv + col;
                const bool hidden = col > pos || (c.edge && (t == 0 || (col + t) % 17 == 0));
                mask[i] = hidden ? masked : ggml_fp32_to_fp16(0.0f);
                indices[i] = col <= pos ? std::min(pos - col, bins - 1) : bins - 1;
            }
        }
    }
};

std::vector<float> run(ggml_backend_t backend, test_case c, const inputs & in, int repeats) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    GGML_ASSERT(ctx);
    auto * q_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, c.queries);
    auto * k_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, width, kv_heads, c.kv);
    auto * v_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, width, kv_heads, c.kv);
    auto * q = ggml_permute(ctx, q_storage, 0, 2, 1, 3);
    auto * k = ggml_permute(ctx, k_storage, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx, v_storage, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.kv, c.queries);
    auto * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, c.queries);
    auto * indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.kv, c.queries);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(width)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(out, sinks);
    ggml_flash_attn_ext_set_bias(out, bias, indices);
    GGML_ASSERT(ggml_prec_set_acc(out, c.prec));
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_tensor_set(q_storage, in.q.data(), 0, ggml_nbytes(q_storage));
    ggml_backend_tensor_set(k_storage, in.k.data(), 0, ggml_nbytes(k_storage));
    ggml_backend_tensor_set(v_storage, in.v.data(), 0, ggml_nbytes(v_storage));
    ggml_backend_tensor_set(mask, in.mask.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(bias, in.bias.data(), 0, ggml_nbytes(bias));
    ggml_backend_tensor_set(indices, in.indices.data(), 0, ggml_nbytes(indices));
    ggml_backend_tensor_set(sinks, in.sinks.data(), 0, ggml_nbytes(sinks));

    using clock = std::chrono::steady_clock;
    const int warmups = repeats > 0 ? 3 : 0;
    std::vector<double> timings;
    for (int i = 0; i < warmups + std::max(1, repeats); ++i) {
        const auto start = clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        if (repeats > 0 && i >= warmups) {
            timings.push_back(std::chrono::duration<double, std::milli>(clock::now() - start).count());
        }
    }
    if (!timings.empty()) {
        std::sort(timings.begin(), timings.end());
        std::printf("KV=%d queries=%d graph median %.6f ms over %zu samples\n",
                    c.kv, c.queries, timings[timings.size() / 2], timings.size());
    }
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return output;
}

void compare(ggml_backend_t backend, ggml_backend_t cpu, test_case c) {
    inputs in(c);
    const auto actual = run(backend, c, in, 0);
    c.prec = GGML_PREC_F32;
    const auto expected = run(cpu, c, in, 0);
    double sum_err = 0.0, sum_ref = 0.0;
    float max_err = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        GGML_ASSERT(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        GGML_ASSERT(!c.edge || i >= width * heads || actual[i] == 0.0f);
        const double err = double(actual[i]) - expected[i];
        sum_err += err * err;
        sum_ref += double(expected[i]) * expected[i];
        max_err = std::max(max_err, float(std::abs(err)));
    }
    GGML_ASSERT(sum_ref > 0.0);
    std::printf("KV=%d queries=%d edge=%d max error %.8g NMSE %.8g\n", c.kv, c.queries, c.edge, double(max_err), sum_err / sum_ref);
    std::fflush(stdout);
    GGML_ASSERT(max_err <= 0.008f && sum_err / sum_ref <= 5e-4);
}
} // namespace

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2 || argc == 3);
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name(argv[1], nullptr);
    GGML_ASSERT(backend && !ggml_backend_is_cpu(backend));
    if (argc == 3 && std::strcmp(argv[2], "time") == 0) {
        for (const int kv : {8192, 65536, 131072, 172288}) {
            const test_case c{kv, 256, 91, false, GGML_PREC_F32};
            const auto output = run(backend, c, inputs(c), 7);
            GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }));
        }
    } else {
        GGML_ASSERT(argc == 2);
        auto cpu = ggml_backend_cpu_init();
        GGML_ASSERT(cpu);
        ggml_backend_cpu_set_n_threads(cpu, 6);
        for (const test_case c : {test_case{1280, 65, 17, true, GGML_PREC_F32},
                                  test_case{1537, 33, 23, true, GGML_PREC_F32},
                                  test_case{2048, 67, 19, true, GGML_PREC_F32},
                                  test_case{4096, 256, 91, false, GGML_PREC_F32}}) {
            compare(backend, cpu, c);
        }
        ggml_backend_free(cpu);
    }
    ggml_backend_free(backend);
}