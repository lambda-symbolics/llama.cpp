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

static void check(ggml_backend_t backend, int kv, int queries, int streams, int capacity, bool top_k = false) {
    constexpr int width = 256;
    const int kv_heads = top_k ? 2 : 1;
    const int heads = 8 * kv_heads;
    constexpr float scale = 1.0f / 16.0f;
    const int query_rows = queries*streams;
    ggml_context * ctx = ggml_init({1024*1024, nullptr, true});
    GGML_ASSERT(ctx);
    auto * q_storage = top_k ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, queries, streams) :
                               ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, queries, heads, streams);
    auto * q = top_k ? ggml_permute(ctx, q_storage, 0, 2, 1, 3) : q_storage;
    auto * k_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, width, kv_heads, kv, streams);
    auto * v_cache = ggml_dup_tensor(ctx, k_cache);
    auto * k = ggml_permute(ctx, k_cache, 0, 2, 1, 3);
    auto * v = ggml_permute(ctx, v_cache, 0, 2, 1, 3);
    ggml_tensor * picks = nullptr, * scores = nullptr, * blocks = nullptr, * tail = nullptr;
    ggml_tensor * rows;
    if (top_k) {
        picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 512, queries);
        scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv / 4, queries);
        blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, kv / 4);
        tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, queries);
        rows = ggml_top_k_rows(ctx, picks, scores, blocks, tail, kv, capacity);
    } else {
        rows = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, capacity, queries, 1, streams);
    }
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
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, floats.data(), k_data.data(), 0, kv*streams*kv_heads, width, nullptr) == k_data.size());
    fill(floats);
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, floats.data(), v_data.data(), 0, kv*streams*kv_heads, width, nullptr) == v_data.size());

    std::vector<int32_t> row_data(query_rows*capacity, -1);
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::vector<ggml_fp16_t> mask_data(size_t(query_rows)*kv, masked);
    if (top_k) {
        std::vector<int32_t> pool_cells(kv), nominees(size_t(queries)*512, -1), extra(size_t(queries)*3, -1);
        std::vector<float> score_data(size_t(queries)*kv/4, 1.0f);
        for (int i = 0; i < kv; ++i) { pool_cells[i] = i; }
        for (int i = 0; i < queries; ++i) {
            const int count = i % 4 == 0 ? 0 : i % 4 == 1 ? 1 : i % 4 == 2 ? 257 : 512;
            const int first = (i / 2 * 73 + i % 2 * 127) % (kv / 4);
            for (int j = 0; j < count; ++j) {
                const int pool = (first + j) % (kv / 4);
                nominees[i*512 + j] = pool;
                for (int cell = pool*4; cell < pool*4 + 4; ++cell) {
                    mask_data[size_t(i)*kv + cell] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        ggml_backend_tensor_set(picks, nominees.data(), 0, ggml_nbytes(picks));
        ggml_backend_tensor_set(scores, score_data.data(), 0, ggml_nbytes(scores));
        ggml_backend_tensor_set(blocks, pool_cells.data(), 0, ggml_nbytes(blocks));
        ggml_backend_tensor_set(tail, extra.data(), 0, ggml_nbytes(tail));
    } else {
        for (int i = 0; i < query_rows; ++i) {
            const int count = i % 4 == 0 ? 0 : i % 4 == 1 ? 1 : i % 4 == 2 ? capacity / 2 : capacity;
            for (int j = 0; j < count; ++j) {
                const int cell = count == 1 ? kv - 1 - i : int(int64_t(j)*(kv-1)/(count-1));
                row_data[i*capacity + j] = cell;
                mask_data[size_t(i)*kv + cell] = ggml_fp32_to_fp16(0.0f);
            }
            if (count < capacity) {
                row_data[(i+1)*capacity - 1] = kv;
            }
        }
    }

    auto transfer = [&](ggml_tensor * q_, ggml_tensor * k_, ggml_tensor * v_) {
        ggml_backend_tensor_set(q_, q_data.data(), 0, ggml_nbytes(q_));
        ggml_backend_tensor_set(k_, k_data.data(), 0, ggml_nbytes(k_));
        ggml_backend_tensor_set(v_, v_data.data(), 0, ggml_nbytes(v_));
    };
    transfer(q_storage, k_cache, v_cache);
    if (!top_k) {
        ggml_backend_tensor_set(rows, row_data.data(), 0, ggml_nbytes(rows));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buffer);

    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * q_ref_storage = ggml_dup_tensor(ctx, q_storage);
    auto * q_ref = top_k ? ggml_permute(ctx, q_ref_storage, 0, 2, 1, 3) : q_ref_storage;
    auto * k_ref_storage = ggml_dup_tensor(ctx, k_cache);
    auto * v_ref_storage = ggml_dup_tensor(ctx, v_cache);
    auto * k_ref = ggml_permute(ctx, k_ref_storage, 0, 2, 1, 3);
    auto * v_ref = ggml_permute(ctx, v_ref_storage, 0, 2, 1, 3);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, queries, 1, streams);
    auto * ref = ggml_flash_attn_ext(ctx, q_ref, k_ref, v_ref, mask, scale, 0.0f, 0.0f);
    GGML_ASSERT(ggml_prec_set_acc(ref, GGML_PREC_F32));
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, ref);
    auto ref_buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(ref_buffer);
    transfer(q_ref_storage, k_ref_storage, v_ref_storage);
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    GGML_ASSERT(ggml_backend_graph_compute(cpu, reference) == GGML_STATUS_SUCCESS);
    std::vector<float> expected(output.size());
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));

    float max_error = 0.0f;
    for (size_t i = 0; i < output.size(); ++i) {
        const bool empty = (i / (width*heads)) % 4 == 0;
        const float err = std::abs(output[i] - expected[i]);
        GGML_ASSERT(std::isfinite(output[i]) && std::isfinite(expected[i]));
        GGML_ASSERT(!empty || output[i] == 0.0f);
        max_error = std::max(max_error, err);
    }
    std::printf("%s KV=%d queries=%d streams=%d capacity=%d: max error %.8g\n",
                ggml_backend_name(backend), kv, queries, streams, capacity, double(max_error));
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
    check(backend, 16384, 896, 1, 2051, true);
    ggml_backend_free(backend);
}
