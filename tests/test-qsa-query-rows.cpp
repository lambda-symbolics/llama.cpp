#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int kv, int queries, int streams, int capacity,
        int kv_heads = 1, int single_count = 0) {
    constexpr int width = 256;
    const int heads = 8*kv_heads;
    constexpr float scale = 1.0f / 16.0f;
    const int query_rows = queries*streams;
    ggml_context * ctx = ggml_init({1024*1024, nullptr, true});
    GGML_ASSERT(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, queries, heads, streams);
    auto * k_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, width, kv_heads, kv, streams);
    auto * v_cache = ggml_dup_tensor(ctx, k_cache);
    auto * k = ggml_permute(ctx, k_cache, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx, v_cache, 0, 2, 1, 3);
    auto * rows = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, capacity, queries, 1, streams);
    auto * out = ggml_flash_attn_query_rows(ctx, q, k, v, rows, scale);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    std::mt19937 rng(0x515341);
    auto fill = [&](std::vector<float> & x) {
        for (auto & val : x) {
            val = float(int(rng() % 129) - 64) / 64.0f;
        }
    };
    std::vector<float> q_data(ggml_nelements(q));
    std::vector<float> floats(ggml_nelements(k));
    std::vector<uint8_t> k_data(ggml_nbytes(k));
    std::vector<uint8_t> v_data(ggml_nbytes(v));
    fill(q_data);
    fill(floats);
    const int cache_rows = kv*streams*kv_heads;
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, floats.data(), k_data.data(), 0, cache_rows, width, nullptr) == k_data.size());
    fill(floats);
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, floats.data(), v_data.data(), 0, cache_rows, width, nullptr) == v_data.size());

    std::vector<int32_t> row_data(query_rows*capacity, -1);
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::vector<ggml_fp16_t> mask_data(size_t(query_rows)*kv, masked);
    const auto selected_count = [&](int row) {
        if (queries == 1) {
            return single_count;
        }
        switch (row % 4) {
            case 0: return 0;
            case 1: return 1;
            case 2: return capacity / 2;
            default: return capacity;
        }
    };
    for (int i = 0; i < query_rows; ++i) {
        const int count = selected_count(i);
        for (int j = 0; j < count; ++j) {
            const int cell = count == 1 ? kv - 1 - i : int(int64_t(j)*(kv-1)/(count-1));
            row_data[i*capacity + j] = cell;
            mask_data[size_t(i)*kv + cell] = ggml_fp32_to_fp16(0.0f);
        }
        if (count < capacity) {
            row_data[(i+1)*capacity - 1] = kv;
        }
    }

    auto transfer = [&](ggml_tensor * q_, ggml_tensor * k_, ggml_tensor * v_) {
        ggml_backend_tensor_set(q_, q_data.data(), 0, ggml_nbytes(q_));
        ggml_backend_tensor_set(k_, k_data.data(), 0, ggml_nbytes(k_));
        ggml_backend_tensor_set(v_, v_data.data(), 0, ggml_nbytes(v_));
    };
    transfer(q, k_cache, v_cache);
    ggml_backend_tensor_set(rows, row_data.data(), 0, ggml_nbytes(rows));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buffer);

    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * q_ref = ggml_dup_tensor(ctx, q);
    auto * k_ref_cache = ggml_dup_tensor(ctx, k_cache);
    auto * v_ref_cache = ggml_dup_tensor(ctx, v_cache);
    auto * k_ref = ggml_permute(ctx, k_ref_cache, 0, 2, 1, 3);
    auto * v_ref = ggml_permute(ctx, v_ref_cache, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, queries, 1, streams);
    auto * ref = ggml_flash_attn_ext(ctx, q_ref, k_ref, v_ref, mask, scale, 0.0f, 0.0f);
    GGML_ASSERT(ggml_prec_set_acc(ref, GGML_PREC_F32));
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, ref);
    auto ref_buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(ref_buffer);
    transfer(q_ref, k_ref_cache, v_ref_cache);
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    GGML_ASSERT(ggml_backend_graph_compute(cpu, reference) == GGML_STATUS_SUCCESS);
    std::vector<float> expected(output.size());
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));

    float max_error = 0.0f;
    for (size_t i = 0; i < output.size(); ++i) {
        const bool empty = selected_count(i / (width*heads)) == 0;
        const float err = std::abs(output[i] - expected[i]);
        GGML_ASSERT(std::isfinite(output[i]) && std::isfinite(expected[i]));
        GGML_ASSERT(!empty || output[i] == 0.0f);
        max_error = std::max(max_error, err);
    }
    std::printf("%s KV=%d queries=%d streams=%d capacity=%d KV-heads=%d first-count=%d: max error %.8g\n",
                ggml_backend_name(backend), kv, queries, streams, capacity, kv_heads, selected_count(0), double(max_error));
    std::fflush(stdout);
    GGML_ASSERT(max_error <= (ggml_backend_is_cpu(backend) ? 0.0f : 0.003f));
    ggml_backend_buffer_free(ref_buffer);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc <= 2);
    ggml_backend_load_all();
    auto backend = argc == 2 ? ggml_backend_init_by_name(argv[1], nullptr) : ggml_backend_cpu_init();
    GGML_ASSERT(backend);
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, 4);
    }
    check(backend, 4097, 4, 2, 2051);
    check(backend, 8192, 4, 1, 17);
    check(backend, 8192, 128, 1, 17);
    check(backend, 16384, 896, 1, 257);
    check(backend, 16384, 960, 1, 257);
    check(backend, 16384, 1024, 1, 257);
    check(backend, 176128, 64, 1, 2051);
    for (int count : {0, 1, 1024}) {
        check(backend, 8192, 1, 1, 2051, 2, count);
    }
    check(backend, 172032, 1, 1, 2051, 2, 2051);
    ggml_backend_free(backend);
}
