#include "qsa-query-tile-inputs.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string_view>

namespace {
using namespace qsa_tile;
constexpr int dim = 256;
constexpr int kv_heads = 2;
constexpr int heads = 16;
constexpr int blocks = dim / 32;
constexpr int samples = 21;
constexpr float scale = 1.0f / 16;

struct q8_block {
    uint16_t scale_bits;
    int8_t qs[32];
};
static_assert(sizeof(q8_block) == 34);

using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct arm {
    context_ptr ctx{ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free};
    buffer_ptr buf{nullptr, ggml_backend_buffer_free};
    ggml_tensor * out = nullptr;
    ggml_cgraph * graph = nullptr;
};

void init_arm(arm & a, ggml_backend_t backend, const inputs & in,
        const std::vector<q8_block> & k, const std::vector<q8_block> & v,
        const std::vector<float> & q, uint32_t depth, uint32_t tile) {
    const uint32_t groups = tile ? queries / tile : 1;
    const uint32_t cols = tile ? in.union_offsets[1] : depth;
    const uint32_t rows = tile ? tile : queries;
    auto * ctx = a.ctx.get();
    GGML_ASSERT(ctx);
    auto * kt = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, dim, kv_heads, depth);
    auto * vt = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, dim, kv_heads, depth);
    auto * kp = ggml_permute(ctx, kt, 0, 2, 1, 3);
    auto * vp = ggml_permute(ctx, vt, 0, 2, 1, 3);
    auto * qt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, rows, heads, groups);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cols, rows, 1, groups);
    ggml_tensor * indices = nullptr;
    if (tile) {
        GGML_ASSERT(in.union_cells.size() == size_t(cols) * groups);
        indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cols, groups);
        a.out = ggml_flash_attn_ext_rows(ctx, qt, kp, vp, mask, indices, scale, 0, 0);
    } else {
        a.out = ggml_flash_attn_ext(ctx, qt, kp, vp, mask, scale, 0, 0);
        ggml_flash_attn_ext_set_n_kv_max(a.out, row_capacity);
    }
    GGML_ASSERT(ggml_prec_set_acc(a.out, GGML_PREC_F32));
    GGML_ASSERT(ggml_backend_supports_op(backend, a.out));
    a.graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(a.graph, a.out);
    a.buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(a.buf);
    ggml_backend_tensor_set(kt, k.data(), 0, ggml_nbytes(kt));
    ggml_backend_tensor_set(vt, v.data(), 0, ggml_nbytes(vt));
    std::vector<float> q_layout(q.size());
    std::vector<uint16_t> m(size_t(queries) * cols, 0xfc00);
    for (uint32_t t = 0; t < queries; ++t) {
        for (int h = 0; h < heads; ++h) {
            const size_t dst = size_t(t / rows) * heads * rows + h * rows + t % rows;
            std::copy_n(q.data() + (t * heads + h) * dim, dim, q_layout.data() + dst * dim);
        }
        const auto & selected = tile ? in.row_slots : in.rows;
        for (uint32_t j = 0; j < row_capacity; ++j) {
            m[size_t(t) * cols + selected[t * row_capacity + j]] = 0;
        }
    }
    ggml_backend_tensor_set(qt, q_layout.data(), 0, ggml_nbytes(qt));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    if (indices) {
        ggml_backend_tensor_set(indices, in.union_cells.data(), 0, ggml_nbytes(indices));
    }
}

std::vector<float> cpu_row(const inputs & in, const std::vector<q8_block> & k,
        const std::vector<q8_block> & v, const std::vector<float> & q, uint32_t t, int h) {
    std::vector<float> result(dim);
    float sum = 0;
    const float * query = q.data() + (t * heads + h) * dim;
    for (uint32_t j = 0; j < row_capacity; ++j) {
        const size_t row = in.rows[t * row_capacity + j];
        const size_t pos = (row * kv_heads + h / (heads / kv_heads)) * blocks;
        float dot = 0;
        for (int d = 0; d < dim; ++d) {
            dot += query[d] * (float(k[pos + d / 32].qs[d % 32]) / 128);
        }
        const float weight = std::exp(dot * scale);
        sum += weight;
        for (int d = 0; d < dim; ++d) {
            result[d] += weight * (float(v[pos + d / 32].qs[d % 32]) / 128);
        }
    }
    for (float & value : result) {
        value /= sum;
    }
    return result;
}

void run(ggml_backend_t backend, workload w, uint32_t tile) {
    const auto in = make_inputs(w, tile);
    std::mt19937 rng(48162);
    std::vector<q8_block> k(size_t(w.depth) * kv_heads * blocks), v(k.size());
    std::vector<float> q(size_t(dim) * heads * queries);
    for (auto * data : {&k, &v}) {
        for (auto & block : *data) {
            block.scale_bits = 0x2000;
            for (auto & value : block.qs) {
                value = int8_t(int(rng() % 255) - 127);
            }
        }
    }
    for (float & value : q) {
        value = float(int(rng() % 255) - 127) / 128;
    }
    std::array<arm, 2> arms;
    init_arm(arms[0], backend, in, k, v, q, w.depth, 0);
    init_arm(arms[1], backend, in, k, v, q, w.depth, tile);
    const double ratio = double(in.rows.size()) / in.union_cells.size();
    std::printf("depth=%u tile=%u union_columns=%u selections_per_cell=%.3f\n", w.depth, tile, in.union_offsets[1], ratio);
    auto compute = [&](unsigned i) {
        const auto start = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, arms[i].graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    auto verify = [&]() {
        std::array<std::vector<float>, 2> data;
        for (unsigned i = 0; i < arms.size(); ++i) {
            data[i].resize(q.size());
            ggml_backend_tensor_get(arms[i].out, data[i].data(), 0, ggml_nbytes(arms[i].out));
        }
        float max_diff = 0, cpu_diff = 0;
        for (size_t j = 0; j < q.size(); ++j) {
            GGML_ASSERT(std::isfinite(data[0][j]) && std::isfinite(data[1][j]));
            max_diff = std::max(max_diff, std::abs(data[0][j] - data[1][j]));
        }
        for (uint32_t t : {0u, tile - 1, tile, 127u, 255u, queries - 1}) {
            for (int h : {0, 7, 8, 15}) {
                const auto ref = cpu_row(in, k, v, q, t, h);
                for (const auto & got : data) {
                    for (int d = 0; d < dim; ++d) {
                        cpu_diff = std::max(cpu_diff, std::abs(got[(t * heads + h) * dim + d] - ref[d]));
                    }
                }
            }
        }
        std::printf("max_absolute_difference=%.6g cpu_sample_max_absolute_difference=%.6g\n", max_diff, cpu_diff);
        GGML_ASSERT(max_diff < 0.0005f && cpu_diff < 0.0005f);
    };
    for (unsigned j = 0; j < 4; ++j) {
        compute(j & 1);
        compute(1 - (j & 1));
    }
    verify();
    std::array<std::vector<double>, 2> elapsed;
    for (unsigned j = 0; j < samples; ++j) {
        for (unsigned offset : {0u, 1u}) {
            const unsigned i = (j + offset) & 1;
            elapsed[i].push_back(compute(i));
        }
    }
    verify();
    for (auto & times : elapsed) {
        std::sort(times.begin(), times.end());
    }
    std::printf("samples=%u baseline_ms=%.4f tiled_ms=%.4f speedup=%.3f\n", samples,
            elapsed[0][samples / 2], elapsed[1][samples / 2], elapsed[0][samples / 2] / elapsed[1][samples / 2]);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && (argc != 2 || std::string_view(argv[1]) != "--inputs-only")) {
        return 2;
    }
    if (argc == 2) {
        for (auto tile : {8u, 16u}) {
            const auto & cases = tile == 8 ? cases8 : cases16;
            for (auto w : cases) {
                const auto in = make_inputs(w, tile);
                for (uint32_t t = 0; t < queries; ++t) {
                    const size_t start = size_t(t) * row_capacity;
                    for (size_t j = start; j < start + row_capacity; ++j) {
                        GGML_ASSERT(in.rows[j] == in.union_cells[in.union_offsets[t / tile] + in.row_slots[j]]);
                        GGML_ASSERT(in.rows[j] <= w.depth - queries + t);
                        GGML_ASSERT(j == start || in.rows[j] > in.rows[j - 1]);
                    }
                }
                std::printf("depth=%u tile=%u ordered_rows=%u union_cells=%zu\n", w.depth, tile, queries, in.union_cells.size());
            }
        }
        return 0;
    }
    GGML_ASSERT(ggml_backend_vk_get_device_count() == 1);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_vk_init(0), ggml_backend_free);
    GGML_ASSERT(backend);
    for (const auto tile : {8u, 16u}) {
        const auto & cases = tile == 8 ? cases8 : cases16;
        for (auto w : cases) {
            run(backend.get(), w, tile);
        }
    }
}
