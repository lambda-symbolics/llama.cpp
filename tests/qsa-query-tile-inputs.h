#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace qsa_tile {

constexpr uint32_t queries = 512;
constexpr uint32_t pools_per_query = 512;
constexpr uint32_t cells_per_pool = 4;
constexpr uint32_t tail_cells = 3;
constexpr uint32_t row_capacity = pools_per_query * cells_per_pool + tail_cells;

struct workload {
    uint32_t depth;
    uint32_t shared_pools;
};

// Choose the common pool count to approximate the observed selections per union.
// This models the ratio, not the distribution of overlap in real groups.
constexpr workload cases8[] = {{16384, 457}, {32768, 417}, {77824, 344}, {131072, 350}};
constexpr workload cases16[] = {{16384, 472}, {32768, 444}, {77824, 385}, {131072, 386}};

struct inputs {
    std::vector<uint32_t> rows;
    std::vector<uint32_t> union_cells;
    std::vector<uint32_t> union_offsets;
    std::vector<uint32_t> row_slots;
};

inline inputs make_inputs(workload w, uint32_t tile_queries) {
    assert(tile_queries == 8 || tile_queries == 16);
    assert(w.shared_pools <= pools_per_query);
    assert(w.depth > queries && (w.depth - queries) % cells_per_pool == 0);
    const uint32_t eligible = (w.depth - queries) / cells_per_pool - 1;
    const uint32_t private_pools = pools_per_query - w.shared_pools;
    const uint32_t tile_pool_count = w.shared_pools + tile_queries * private_pools;
    assert(eligible >= tile_pool_count);

    std::mt19937 rng(48161);
    std::vector<uint32_t> pools(eligible);
    std::iota(pools.begin(), pools.end(), 0);
    inputs out;
    out.rows.reserve(queries * row_capacity);
    out.row_slots.reserve(queries * row_capacity);
    out.union_offsets.push_back(0);
    for (uint32_t group = 0; group < queries; group += tile_queries) {
        std::shuffle(pools.begin(), pools.end(), rng);
        const size_t first = out.rows.size();
        for (uint32_t q = group; q < group + tile_queries; ++q) {
            auto append_pool = [&](uint32_t i) {
                const uint32_t cell = pools[i] * cells_per_pool;
                for (uint32_t c = 0; c < cells_per_pool; ++c) {
                    out.rows.push_back(cell + c);
                }
            };
            for (uint32_t i = 0; i < w.shared_pools; ++i) {
                append_pool(i);
            }
            for (uint32_t i = 0; i < private_pools; ++i) {
                append_pool(w.shared_pools + (q - group) * private_pools + i);
            }
            for (uint32_t i = 0; i < tail_cells; ++i) {
                out.rows.push_back(w.depth - queries + q - i);
            }
            std::sort(out.rows.end() - row_capacity, out.rows.end());
        }
        std::vector<uint32_t> cells(out.rows.begin() + first, out.rows.end());
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        for (size_t i = first; i < out.rows.size(); ++i) {
            const auto it = std::lower_bound(cells.begin(), cells.end(), out.rows[i]);
            assert(it != cells.end() && *it == out.rows[i]);
            out.row_slots.push_back(uint32_t(it - cells.begin()));
        }
        out.union_cells.insert(out.union_cells.end(), cells.begin(), cells.end());
        out.union_offsets.push_back(uint32_t(out.union_cells.size()));
    }
    return out;
}

} // namespace qsa_tile
