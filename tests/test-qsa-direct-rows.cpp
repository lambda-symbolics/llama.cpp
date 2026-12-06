// Standalone oracle for qsa_direct_rows.comp, with optional Vulkan byte checks.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#ifdef QSA_DIRECT_ROWS_VULKAN
#include "qsa-direct-rows-vulkan.h"
#endif

namespace {
constexpr uint32_t block_size = 256;
constexpr uint32_t n_top = 512;
constexpr uint32_t n_rows = 6;
#ifdef QSA_DIRECT_ROWS_VULKAN
const char * shader_path = nullptr;
uint32_t device_index = 0;
#endif

float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Model the shared bitset, contiguous word ranges and workgroup scan on the CPU.
std::vector<int32_t> direct_rows(uint32_t kv, uint32_t n_pick, uint32_t cap,
        const std::vector<int32_t> & top, const std::vector<float> & score,
        const std::vector<int32_t> & pools, const std::vector<int32_t> & tails) {
    const uint32_t words = (kv + 31) / 32;
    const uint32_t run = (words + block_size - 1) / block_size;
    std::vector<int32_t> output(n_rows * cap, -1);
    for (uint32_t row = 0; row < n_rows; ++row) {
        std::vector<uint32_t> bits(words, 0);
        auto keep = [&](int32_t cell) {
            if (cell >= 0 && uint32_t(cell) < kv) {
                bits[uint32_t(cell) >> 5] |= 1u << (uint32_t(cell) & 31u);
            }
        };
        for (uint32_t j = 0; j < n_top; ++j) {
            const int32_t pick = top[row * n_top + j];
            if (pick < 0 || uint32_t(pick) >= n_pick) {
                continue;
            }
            uint32_t s;
            std::memcpy(&s, &score[row * n_pick + uint32_t(pick)], sizeof(s));
            if (s == 0xFF800000u || (s & 0x7FFFFFFFu) > 0x7F800000u) {
                continue;
            }
            for (uint32_t k = 0; k < 4; ++k) {
                keep(pools[uint32_t(pick) * 4 + k]);
            }
        }
        for (uint32_t k = 0; k < 3; ++k) {
            keep(tails[row * 3 + k]);
        }
        std::array<uint32_t, block_size> count{};
        std::array<uint32_t, block_size> scan{};
        for (uint32_t tid = 0; tid < block_size; ++tid) {
            const uint32_t begin = std::min(tid * run, words);
            const uint32_t end = std::min(begin + run, words);
            for (uint32_t w = begin; w < end; ++w) {
                count[tid] += __builtin_popcount(bits[w]);
            }
            scan[tid] = count[tid];
        }
        for (uint32_t off = 1; off < block_size; off <<= 1) {
            const auto previous = scan;
            for (uint32_t tid = off; tid < block_size; ++tid) {
                scan[tid] += previous[tid - off];
            }
        }
        for (uint32_t tid = 0; tid < block_size; ++tid) {
            uint32_t slot = scan[tid] - count[tid];
            const uint32_t begin = std::min(tid * run, words);
            const uint32_t end = std::min(begin + run, words);
            for (uint32_t w = begin; w < end && slot < cap; ++w) {
                uint32_t word = bits[w];
                while (word && slot < cap) {
                    output[row * cap + slot++] = int32_t(w * 32 + __builtin_ctz(word));
                    word &= word - 1;
                }
            }
        }
    }
    return output;
}

void check(uint32_t kv) {
    const uint32_t n_pick = kv / 4;
    std::mt19937 rng(0x515341);
    std::vector<int32_t> top(n_rows * n_top, -1);
    std::vector<float> score(n_rows * n_pick, 1.0f);
    std::vector<int32_t> pools(n_pick * 4);
    std::vector<int32_t> tails(n_rows * 3, -1);
    for (uint32_t i = 0; i < pools.size(); ++i) {
        pools[i] = int32_t(i);
    }
    pools[0] = -1; pools[1] = int32_t(kv); pools[2] = 31; pools[3] = 32;
    pools[4] = std::numeric_limits<int32_t>::min();
    pools[5] = std::numeric_limits<int32_t>::max();
    pools[6] = 32; pools[7] = 32;
    tails[0] = int32_t(kv); tails[1] = std::numeric_limits<int32_t>::max();
    // Empty row, tail-only row, overlapping pools, full row, special scores, random row.
    std::fill_n(top.begin() + n_top, n_top, 2);
    score[n_pick + 2] = -INFINITY;
    tails[3] = 0; tails[4] = 31; tails[5] = int32_t(kv - 1);
    std::fill_n(top.begin() + 2 * n_top, n_top, 0);
    score[2 * n_pick] = INFINITY;
    tails[6] = 32; tails[7] = int32_t(kv - 1);
    for (uint32_t j = 0; j < n_top; ++j) {
        top[3 * n_top + j] = int32_t(j + 16);
    }
    tails[9] = int32_t(kv - 3); tails[10] = int32_t(kv - 2); tails[11] = int32_t(kv - 1);
    const uint32_t patterns[] = {0, 0x80000000u, 1, 0x80000001u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFC00001u, 0x7F800001u, 0xFF800001u};
    for (uint32_t j = 0; j < sizeof(patterns) / sizeof(patterns[0]); ++j) {
        top[4 * n_top + j] = int32_t(j);
        score[4 * n_pick + j] = from_bits(patterns[j]);
    }
    top[4 * n_top + 12] = int32_t(n_pick);
    top[4 * n_top + 13] = std::numeric_limits<int32_t>::min();
    tails[12] = 31; tails[13] = 32; tails[14] = 63;
    for (uint32_t j = 0; j < n_top; ++j) {
        top[5 * n_top + j] = int32_t(rng() % (n_pick + 4)) - 2;
    }
    for (uint32_t j = 0; j < n_pick; ++j) {
        score[5 * n_pick + j] = from_bits(patterns[rng() % 12]);
    }
    tails[15] = int32_t(kv - 1); tails[16] = int32_t(kv); tails[17] = 31;

    ggml_init_params params{32 * 1024 * 1024, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    ggml_tensor * keep = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv);
    ggml_tensor * picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_rows);
    ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pick, n_rows);
    ggml_tensor * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_pick);
    ggml_tensor * extra = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n_rows);
    std::memset(keep->data, 0, ggml_nbytes(keep));
    std::memcpy(picks->data, top.data(), ggml_nbytes(picks));
    std::memcpy(scores->data, score.data(), ggml_nbytes(scores));
    std::memcpy(blocks->data, pools.data(), ggml_nbytes(blocks));
    std::memcpy(extra->data, tails.data(), ggml_nbytes(extra));
    ggml_tensor * mask = ggml_top_k_mask(ctx, keep, picks, scores, blocks, extra);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, mask);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);

    for (uint32_t cap : {0u, 17u, 2051u}) {
        const auto actual = direct_rows(kv, n_pick, cap, top, score, pools, tails);
        std::vector<int32_t> expected(n_rows * cap, -1);
        for (uint32_t row = 0; row < n_rows; ++row) {
            uint32_t slot = 0;
            for (uint32_t k = 0; k < kv && slot < cap; ++k) {
                // Match flash_attn_sparse_compact's finite F16 mask scan and truncation.
                const float value = ggml_fp16_to_fp32(static_cast<ggml_fp16_t *>(mask->data)[row * kv + k]);
                if (std::isfinite(value)) {
                    expected[row * cap + slot++] = int32_t(k);
                }
            }
        }
        assert(actual == expected);
#ifdef QSA_DIRECT_ROWS_VULKAN
        const auto gpu = qsa_vk::rows(shader_path, device_index, kv, n_pick, n_top, n_rows, cap, top, score, pools, tails);
        if (!expected.empty() && std::memcmp(gpu.data(), expected.data(), expected.size() * sizeof(int32_t)) != 0) {
            for (size_t i = 0; i < expected.size(); ++i) {
                if (gpu[i] != expected[i]) {
                    std::fprintf(stderr, "KV=%u cap=%u row=%zu slot=%zu: GPU=%d CPU=%d\n", kv, cap, i / cap, i % cap, gpu[i], expected[i]);
                    break;
                }
            }
            GGML_ASSERT(false);
        }
#endif
        if (cap == 2051) {
            assert(actual[0] == -1);
            assert(actual[cap] == 0 && actual[cap + 1] == 31 && actual[cap + 2] == int32_t(kv - 1) && actual[cap + 3] == -1);
            assert(actual[2 * cap] == 31 && actual[2 * cap + 1] == 32 && actual[2 * cap + 2] == int32_t(kv - 1) && actual[2 * cap + 3] == -1);
            assert(actual[4 * cap - 1] == int32_t(kv - 1));
        }
    }
    ggml_free(ctx);
    std::printf("KV=%u: 6 rows x 3 capacities matched CPU TOP_K_MASK plus finite ordered compaction\n", kv);
}
} // namespace

int main(int argc, char ** argv) {
#ifdef QSA_DIRECT_ROWS_VULKAN
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s direct_rows.spv [device_index]\n", argv[0]);
        return 2;
    }
    shader_path = argv[1];
    if (argc == 3) {
        char * end = nullptr;
        const unsigned long index = std::strtoul(argv[2], &end, 10);
        GGML_ASSERT(end != argv[2] && *end == '\0' && index <= UINT32_MAX);
        device_index = uint32_t(index);
    }
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
#endif
    check(176128);
    check(176127);
#ifdef QSA_DIRECT_ROWS_VULKAN
    std::puts("CPU mirror and actual Vulkan output bytes matched the CPU oracle; output guards passed");
#else
    std::puts("CPU oracle passed; the GLSL shader was not executed");
#endif
}
