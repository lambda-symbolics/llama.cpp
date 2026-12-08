#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int32_t kv, int32_t capacity, int n_queries = 3, int n_streams = 2) {
    constexpr int n_picks = 512;
    const int n_rows = n_queries*n_streams;
    const int n_pools = kv/4;
    ggml_context * ctx = ggml_init({32*1024*1024, nullptr, false});
    GGML_ASSERT(ctx);
    auto * keep = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv);
    auto * picks = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_picks, n_queries, 1, n_streams);
    auto * scores = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pools, n_queries, 1, n_streams);
    auto * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_pools);
    auto * tail = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 3, n_queries, 1, n_streams);
    std::memset(keep->data, 0, ggml_nbytes(keep));
    auto * p = static_cast<int32_t *>(picks->data);
    auto * s = static_cast<float *>(scores->data);
    auto * b = static_cast<int32_t *>(blocks->data);
    auto * t = static_cast<int32_t *>(tail->data);
    std::mt19937 rng(0x515341);
    const uint32_t score_bits[] = {0, 0x80000000u, 1, 0x80000001u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00001u, 0xffc00001u, 0x7f800001u, 0xff800001u};
    for (int i = 0; i < 4*n_pools; ++i) {
        b[i] = i;
    }
    b[0] = -1;
    b[1] = kv;
    b[2] = 31;
    b[3] = 32;
    for (int row = 0; row < n_rows; ++row) {
        const int scenario = n_rows == 1 ? 4 : row;
        for (int i = 0; i < n_picks; ++i) {
            p[row*n_picks + i] = scenario < 2 ? -1 : scenario == 2 ? 0 : scenario == 3 ? i + 16 : int(rng() % (n_pools + 4)) - 2;
        }
        for (int i = 0; i < n_pools; ++i) {
            const uint32_t bits = scenario < 4 ? 0x3f800000u : score_bits[rng() % 12];
            std::memcpy(&s[row*n_pools + i], &bits, sizeof(bits));
        }
        t[row*3 + 0] = scenario == 0 ? kv : 31;
        t[row*3 + 1] = scenario == 3 ? kv - 2 : -1;
        t[row*3 + 2] = scenario == 0 ? -1 : kv - 1;
        if (scenario == 4) {
            for (int i = 0; i < 12; ++i) {
                p[row*n_picks + i] = i;
                std::memcpy(&s[row*n_pools + i], &score_bits[i], sizeof(score_bits[i]));
            }
        }
    }
    auto * mask = ggml_top_k_mask(ctx, keep, picks, scores, blocks, tail);
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, mask);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, reference, 3) == GGML_STATUS_SUCCESS);

    auto * gpu_ctx = ggml_init({1024*1024, nullptr, true});
    GGML_ASSERT(gpu_ctx);
    auto * picks_copy = ggml_dup_tensor(gpu_ctx, picks);
    auto * scores_copy = ggml_dup_tensor(gpu_ctx, scores);
    auto * blocks_copy = ggml_dup_tensor(gpu_ctx, blocks);
    auto * tail_copy = ggml_dup_tensor(gpu_ctx, tail);
    auto * rows = ggml_top_k_rows(gpu_ctx, picks_copy, scores_copy, blocks_copy, tail_copy, kv, capacity);
    GGML_ASSERT(ggml_nbytes(rows) == size_t(capacity)*n_rows*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_supports_op(backend, rows));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gpu_ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(picks_copy, p, 0, ggml_nbytes(picks));
    ggml_backend_tensor_set(scores_copy, s, 0, ggml_nbytes(scores));
    ggml_backend_tensor_set(blocks_copy, b, 0, ggml_nbytes(blocks));
    ggml_backend_tensor_set(tail_copy, t, 0, ggml_nbytes(tail));
    auto * graph = ggml_new_graph(gpu_ctx);
    ggml_build_forward_expand(graph, rows);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<int32_t> result(n_rows*capacity);
    ggml_backend_tensor_get(rows, result.data(), 0, ggml_nbytes(rows));
    const auto * values = static_cast<const ggml_fp16_t *>(mask->data);
    for (int row = 0; row < n_rows; ++row) {
        int slot = 0;
        for (int32_t cell = 0; cell < kv && slot < capacity; ++cell) {
            if (std::isfinite(ggml_fp16_to_fp32(values[row*kv + cell]))) {
                GGML_ASSERT(result[row*capacity + slot++] == cell);
            }
        }
        for (; slot < capacity; ++slot) {
            GGML_ASSERT(result[row*capacity + slot] == -1);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(gpu_ctx);
    ggml_free(ctx);
    std::printf("%s KV=%d capacity=%d: %d rows matched the CPU mask\n", ggml_backend_name(backend), kv, capacity, n_rows);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc <= 2);
    ggml_backend_load_all();
    ggml_backend_t backend = argc == 2 ? ggml_backend_init_by_name(argv[1], nullptr) : ggml_backend_cpu_init();
    GGML_ASSERT(backend);
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, 3);
    }
    for (int32_t kv : {32768, 131072, 176127, 176128}) {
        for (int32_t capacity : {17, 2051}) {
            check(backend, kv, capacity);
        }
    }
    check(backend, 172032, 2051, 1, 1);
    ggml_backend_free(backend);
}
