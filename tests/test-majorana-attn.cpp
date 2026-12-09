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
    bool causal = false;
    bool key_max_edges = false;
};

struct inputs {
    std::vector<float> q, bias, sinks;
    std::vector<ggml_fp16_t> mask;
    std::vector<int32_t> indices, positions;
    std::vector<int32_t> first;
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
        positions.resize(size_t(c.kv) + c.queries);
        if (c.causal) {
            first.assign(c.kv, c.queries);
        }
        for (int col = 0; col < c.kv; ++col) {
            positions[col] = col < c.kv - c.padding ? col : -1;
        }
        if (c.edge) {
            positions[4] = std::numeric_limits<int32_t>::max();
            positions[6] = -1;
            positions[39] = std::numeric_limits<int32_t>::min();
            positions[67] = c.kv - c.padding - c.queries;
            positions[99] = positions[67] - (bins - 1);
        }
        if (c.key_max_edges) {
            for (int tile = 0; tile < 32; ++tile) {
                const int start = tile * 32;
                const int query = c.kv - c.padding - c.queries + 2;
                std::fill_n(positions.begin() + start, 32, query - bins - 1);
                positions[start + (tile + 1) % 32] = query - (bins - 1) + tile % 3 - 1;
                positions[start + (tile + 2) % 32] = -1;
            }
        }
        const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (int t = 0; t < c.queries; ++t) {
            const int pos = c.kv - c.padding - c.queries + t;
            const int32_t query_pos = c.edge && t == 1 ? std::numeric_limits<int32_t>::min() : pos;
            positions[c.kv + t] = query_pos;
            for (int col = 0; col < c.kv; ++col) {
                const size_t i = size_t(t) * c.kv + col;
                const bool hidden = col > pos || (c.key_max_edges && col / 32 == 32 && t < 64) ||
                        (c.edge && (c.causal ? (t == 0 || col == 6 || (col / 32) % 17 == 1) :
                        (t == 0 || (col + t) % 17 == 0)));
                if (c.causal) {
                    if (!hidden) {
                        first[col] = std::min(first[col], t);
                    }
                    GGML_ASSERT(hidden == (t < first[col]));
                }
                mask[i] = hidden ? masked : ggml_fp32_to_fp16(0.0f);
                const int32_t key_pos = positions[col];
                const int64_t distance = int64_t(query_pos) - key_pos;
                indices[i] = key_pos == -1 || distance < 0 || distance >= bins - 1 ? bins - 1 : int32_t(distance);
            }
        }
    }
};

std::vector<float> run(ggml_backend_t backend, test_case c, const inputs & in, int repeats, bool use_positions = false,
        bool use_thresholds = false, bool reject_thresholds = false) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    GGML_ASSERT(ctx);
    auto * q_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, c.queries);
    auto * k_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, width, kv_heads, c.kv);
    auto * v_storage = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, width, kv_heads, c.kv);
    auto * q = ggml_permute(ctx, q_storage, 0, 2, 1, 3);
    auto * k = ggml_permute(ctx, k_storage, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx, v_storage, 0, 2, 1, 3);
    auto * dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.kv, c.queries);
    auto * mask = use_thresholds ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.kv) : dense;
    auto * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, c.queries);
    auto * indices = use_positions ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.kv + c.queries) :
        ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.kv, c.queries);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, dense, 1.0f / std::sqrt(float(width)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(out, sinks);
    if (use_positions) {
        ggml_flash_attn_ext_set_bias_positions(out, bias, indices);
    } else {
        ggml_flash_attn_ext_set_bias(out, bias, indices);
    }
    GGML_ASSERT(ggml_prec_set_acc(out, c.prec));
    if (use_thresholds) {
        GGML_ASSERT(c.causal && use_positions);
        const auto dev = ggml_backend_get_device(backend);
        const auto reg = ggml_backend_dev_backend_reg(dev);
        const auto set_thresholds = (ggml_backend_dev_set_fa_causal_thresholds_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_set_fa_causal_thresholds");
        const bool accepted = set_thresholds && set_thresholds(dev, out, mask);
        GGML_ASSERT(accepted != reject_thresholds);
        if (reject_thresholds) {
            GGML_ASSERT(out->src[3] == dense);
            ggml_free(ctx);
            return {};
        }
        GGML_ASSERT(out->src[3] == mask);
    }
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    for (auto * input : {q_storage, k_storage, v_storage, mask, bias, indices, sinks}) {
        ggml_set_input(input);
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(alloc && ggml_gallocr_alloc_graph(alloc, graph));
    GGML_ASSERT(!use_thresholds || !dense->buffer);
    ggml_backend_tensor_set(q_storage, in.q.data(), 0, ggml_nbytes(q_storage));
    ggml_backend_tensor_set(k_storage, in.k.data(), 0, ggml_nbytes(k_storage));
    ggml_backend_tensor_set(v_storage, in.v.data(), 0, ggml_nbytes(v_storage));
    ggml_backend_tensor_set(mask, use_thresholds ? static_cast<const void *>(in.first.data()) : in.mask.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(bias, in.bias.data(), 0, ggml_nbytes(bias));
    ggml_backend_tensor_set(indices, use_positions ? in.positions.data() : in.indices.data(), 0, ggml_nbytes(indices));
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
        std::printf("KV=%d queries=%d positions=%d graph median %.6f ms over %zu samples\n",
                    c.kv, c.queries, use_positions, timings[timings.size() / 2], timings.size());
    }
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return output;
}

void compare(ggml_backend_t backend, ggml_backend_t cpu, test_case c, bool check_positions, bool reject_thresholds = false) {
    inputs in(c);
    const auto actual = run(backend, c, in, 0);
    if (c.causal) {
        const auto compact = run(backend, c, in, 0, true, true, reject_thresholds);
        GGML_ASSERT(reject_thresholds || (actual.size() == compact.size() &&
                    std::memcmp(actual.data(), compact.data(), actual.size() * sizeof(float)) == 0));
    }
    c.prec = GGML_PREC_F32;
    const auto expected = run(cpu, c, in, 0);
    if (check_positions) {
        const auto packed = run(backend, c, in, 0, true);
        const auto packed_cpu = run(cpu, c, in, 0, true);
        GGML_ASSERT(std::memcmp(actual.data(), packed.data(), actual.size() * sizeof(float)) == 0);
        GGML_ASSERT(std::memcmp(expected.data(), packed_cpu.data(), expected.size() * sizeof(float)) == 0);
    }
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
    GGML_ASSERT(argc == 2 || argc == 3 || (argc == 4 && std::strcmp(argv[2], "save-thresholds") == 0));
    ggml_backend_load_all();
    const bool cpu_only = std::strcmp(argv[1], "cpu") == 0;
    auto backend = cpu_only ? ggml_backend_cpu_init() : ggml_backend_init_by_name(argv[1], nullptr);
    GGML_ASSERT(backend);
    if (cpu_only) {
        ggml_backend_cpu_set_n_threads(backend, 6);
    }
    const bool save_thresholds = argc == 4;
    const bool time_thresholds = argc == 3 && std::strcmp(argv[2], "time-thresholds") == 0;
    if (save_thresholds || time_thresholds) {
        GGML_ASSERT(!cpu_only);
        const std::vector<test_case> cases = save_thresholds ? std::vector<test_case>{
            {1600, 65, 19, true, GGML_PREC_F32, true, true},
            {4096, 1024, 91, false, GGML_PREC_F32, true},
            {8192, 1024, 91, true, GGML_PREC_F32, true},
            {8192, 1003, 91, true, GGML_PREC_F32, true},
            {172288, 1024, 91, false, GGML_PREC_F32, true},
            {1537, 67, 19, false, GGML_PREC_F32, true},
        } : std::vector<test_case>{
            {8192, 1024, 91, false, GGML_PREC_F32, true},
            {65536, 1024, 91, false, GGML_PREC_F32, true},
            {172288, 1024, 91, false, GGML_PREC_F32, true},
        };
        FILE * file = save_thresholds ? std::fopen(argv[3], "wb") : nullptr;
        GGML_ASSERT(!save_thresholds || file);
        for (const test_case c : cases) {
            const auto output = run(backend, c, inputs(c), time_thresholds ? 11 : 0, true, c.kv % 32 == 0);
            GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }));
            if (file) {
                GGML_ASSERT(std::fwrite(output.data(), sizeof(float), output.size(), file) == output.size());
            }
        }
        if (file) {
            GGML_ASSERT(std::fclose(file) == 0);
        }
        ggml_backend_free(backend);
        return 0;
    }
    if (argc == 3 && (std::strcmp(argv[2], "check-wide-thresholds") == 0 ||
                      std::strcmp(argv[2], "time-wide-thresholds") == 0)) {
        GGML_ASSERT(!cpu_only);
        if (std::strcmp(argv[2], "check-wide-thresholds") == 0) {
            auto cpu = ggml_backend_cpu_init();
            GGML_ASSERT(cpu);
            ggml_backend_cpu_set_n_threads(cpu, 6);
            for (const int queries : {1024, 1025, 1152}) {
                compare(backend, cpu, {4096, queries, 91, true, GGML_PREC_F32, true}, true);
            }
            ggml_backend_free(cpu);
            const test_case deep{172288, 1152, 91, false, GGML_PREC_F32, true};
            const inputs in(deep);
            const auto dense = run(backend, deep, in, 0, true);
            const auto compact = run(backend, deep, in, 0, true, true);
            GGML_ASSERT(std::all_of(dense.begin(), dense.end(), [](float v) { return std::isfinite(v); }));
            GGML_ASSERT(dense.size() == compact.size() &&
                        std::memcmp(dense.data(), compact.data(), dense.size() * sizeof(float)) == 0);
            for (const test_case c : {test_case{4096, 1153, 91, false, GGML_PREC_F32, true},
                                      test_case{4097, 1152, 91, false, GGML_PREC_F32, true}}) {
                const inputs fallback(c);
                run(backend, c, fallback, 0, true, true, true);
                const auto output = run(backend, c, fallback, 0, true);
                GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }));
            }
            std::printf("Bitwise deep outputs: %zu\n", compact.size());
        } else {
            for (const int kv : {8192, 65536, 172288}) {
                for (const int queries : {1024, 1152, 1152, 1024}) {
                    const test_case c{kv, queries, 91, false, GGML_PREC_F32, true};
                    const auto output = run(backend, c, inputs(c), 11, true, true);
                    GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }));
                }
            }
        }
        ggml_backend_free(backend);
        return 0;
    }
    const bool thresholds = argc == 3 && std::strcmp(argv[2], "thresholds") == 0;
    const bool reject_thresholds = argc == 3 && std::strcmp(argv[2], "reject-thresholds") == 0;
    if (thresholds || reject_thresholds) {
        auto cpu = ggml_backend_cpu_init();
        GGML_ASSERT(cpu);
        ggml_backend_cpu_set_n_threads(cpu, 6);
        for (const test_case c : {test_case{1600, 65, 19, true, GGML_PREC_F32, true, true},
                                  test_case{2048, 67, 19, true, GGML_PREC_F32, true},
                                  test_case{4096, 256, 91, false, GGML_PREC_F32, true},
                                  test_case{8192, 1024, 91, true, GGML_PREC_F32, true}}) {
            compare(backend, cpu, c, true, reject_thresholds);
        }
        const test_case unsupported{1537, 67, 19, false, GGML_PREC_F32, true};
        run(backend, unsupported, inputs(unsupported), 0, true, true, true);
        ggml_backend_free(cpu);
        ggml_backend_free(backend);
        return 0;
    }
    const bool time_positions = argc == 3 && std::strcmp(argv[2], "time-positions") == 0;
    if (argc == 3 && (time_positions || std::strcmp(argv[2], "time") == 0)) {
        for (const int kv : {8192, 65536, 131072, 172288}) {
            const test_case c{kv, 256, 91, false, GGML_PREC_F32};
            const auto output = run(backend, c, inputs(c), 7, time_positions);
            GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }));
        }
    } else {
        const bool check_positions = cpu_only || (argc == 3 && std::strcmp(argv[2], "positions") == 0);
        GGML_ASSERT(argc == 2 || check_positions);
        auto cpu = ggml_backend_cpu_init();
        GGML_ASSERT(cpu);
        ggml_backend_cpu_set_n_threads(cpu, 6);
        for (const test_case c : {test_case{1280, 65, 17, true, GGML_PREC_F32},
                                   test_case{1537, 1, 23, false, GGML_PREC_F32},
                                  test_case{1537, 33, 23, true, GGML_PREC_F32},
                                  test_case{2048, 67, 19, true, GGML_PREC_F32},
                                  test_case{4096, 256, 91, false, GGML_PREC_F32}}) {
            compare(backend, cpu, c, check_positions);
        }
        ggml_backend_free(cpu);
    }
    ggml_backend_free(backend);
}