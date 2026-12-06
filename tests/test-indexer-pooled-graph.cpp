#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int width = 128;
constexpr int heads = 4;
constexpr int graph_size = 128;

void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

ggml_tensor * input(ggml_tensor * tensor) {
    ggml_set_input(tensor);
    return tensor;
}

void test(ggml_backend_t vulkan, ggml_backend_t cpu, int keys, int row_width, bool export_gather, bool intervening_write) {
    const int rows = keys * 4;
    auto * storage = ggml_init({ggml_tensor_overhead(), nullptr, true});
    auto * cache = ggml_new_tensor_2d(storage, GGML_TYPE_Q8_0, row_width, rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(storage, vulkan);
    require(buffer != nullptr, "Could not allocate the cache");
    ggml_backend_buffer_clear(buffer, 0);

    ggml_backend_t backends[] = {vulkan, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, true);
    const size_t pool_offset = ggml_row_size(GGML_TYPE_Q8_0, width);

    std::vector<int32_t> cells(keys);
    for (int i = 0; i < keys; ++i) {
        cells[i] = 4 * (keys - i - 1) + 1;
    }
    cells.back() = cells.front();
    std::vector<ggml_fp16_t> mask_data(keys, ggml_fp32_to_fp16(0.0f));
    mask_data.back() = ggml_fp32_to_fp16(-INFINITY);
    const std::array<float, heads> weights_data = {0.25f, 0.25f, 0.25f, 0.25f};
    std::array<float, width * heads> query_data;
    query_data.fill(1.0f);
    std::vector<float> scores(keys);

    std::array<float, 2> expected = {};
    for (int step = 0; step < 3; ++step) {
        auto * ctx = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(graph_size, false), nullptr, true});
        auto * graph = ggml_new_graph_custom(ctx, graph_size, false);
        auto * pooled = ggml_view_2d(ctx, cache, width, rows, cache->nb[1], pool_offset);
        auto * reps = input(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, keys));
        auto * rep = input(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1));
        auto * fresh = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1));
        auto * raw_query = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, 1));
        auto * weights = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads));
        auto * mask = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, 1));
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, pooled, fresh, rep));
        auto * gather = ggml_get_rows(ctx, pooled, reps);
        if (export_gather) {
            ggml_set_output(gather);
        }
        ggml_build_forward_expand(graph, gather);
        auto * overwrite = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1));
        if (intervening_write) {
            ggml_build_forward_expand(graph, ggml_set_rows(ctx, pooled, overwrite, rep));
        }
        auto * keys_f32 = ggml_reshape_3d(ctx, gather, width, 1, keys);
        auto * query = ggml_scale(ctx, raw_query, 1.0f / width);
        auto * score = ggml_lightning_indexer(ctx, query, keys_f32, weights, mask);
        auto * top = ggml_top_k(ctx, score, 1);
        ggml_set_output(score);
        ggml_set_output(top);
        ggml_build_forward_expand(graph, top);

        require(ggml_backend_sched_alloc_graph(sched, graph), "Could not allocate the graph");
        require(ggml_backend_sched_get_tensor_backend(sched, score) == vulkan, "The scorer was not assigned to Vulkan");
        const int row = step % 2;
        const int32_t rep_id = cells[row];
        std::array<float, width> fresh_data;
        fresh_data.fill(float(step + 1));
        ggml_backend_tensor_set(reps, cells.data(), 0, ggml_nbytes(reps));
        ggml_backend_tensor_set(rep, &rep_id, 0, ggml_nbytes(rep));
        ggml_backend_tensor_set(fresh, fresh_data.data(), 0, ggml_nbytes(fresh));
        ggml_backend_tensor_set(raw_query, query_data.data(), 0, ggml_nbytes(raw_query));
        ggml_backend_tensor_set(weights, weights_data.data(), 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
        if (intervening_write) {
            fresh_data.fill(float(step + 5));
            ggml_backend_tensor_set(overwrite, fresh_data.data(), 0, ggml_nbytes(overwrite));
        }
        require(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS, "Graph compute failed");
        ggml_backend_tensor_get(score, scores.data(), 0, ggml_nbytes(score));
        int32_t picked;
        ggml_backend_tensor_get(top, &picked, 0, sizeof(picked));

        expected[row] = float(step + 1);
        for (int i = 0; i < keys - 1; ++i) {
            const float ref = i < 2 ? expected[i] : 0.0f;
            require(std::abs(scores[i] - ref) < 0.01f, "Incorrect score for a live cell");
        }
        require(scores.back() == -INFINITY, "The masked cell has a finite score");
        require(picked == (expected[0] > expected[1] ? 0 : 1), "Incorrect top key");
        require(std::fwrite(scores.data(), sizeof(float), scores.size(), stdout) == scores.size(), "Could not write scores");
        require(std::fwrite(&picked, sizeof(picked), 1, stdout) == 1, "Could not write the top key");
        if (intervening_write) {
            expected[row] = float(step + 5);
        }
        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
    }
    std::fprintf(stderr, "keys=%d stride=%zu exported=%d intervening_write=%d: matched fresh and older keys, mask and top key\n",
                 keys, cache->nb[1], export_gather, intervening_write);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buffer);
    ggml_free(storage);
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "Usage: test-indexer-pooled-graph fused|exported|alias");
    require(ggml_backend_vk_get_device_count() == 1, "Expected one Vulkan device");
    auto vulkan = ggml_backend_vk_init(0);
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(vulkan && cpu, "Could not initialize the backends");

    if (std::strcmp(argv[1], "fused") == 0) {
        for (const int keys : {63, 64, 65}) {
            test(vulkan, cpu, keys, 288, false, false);
        }
        test(vulkan, cpu, 43008, 256, false, false);
    } else if (std::strcmp(argv[1], "exported") == 0) {
        test(vulkan, cpu, 43008, 256, true, false);
    } else if (std::strcmp(argv[1], "alias") == 0) {
        test(vulkan, cpu, 43008, 256, false, true);
    } else {
        require(false, "Unknown graph case");
    }
    ggml_backend_free(cpu);
    ggml_backend_free(vulkan);
}
