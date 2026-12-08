#pragma once

#include "llama-kv-cells.h"

#include <algorithm>
#include <cstdint>

inline constexpr int32_t llama_relative_pos_empty = -1;

inline bool llama_relative_pos_pack(int32_t * axes, const llama_kv_cells & cells, uint32_t n_kv,
        const llama_pos * queries, uint32_t n_queries) {
    if (n_kv == 0 || n_kv > cells.size() || n_queries == 0) {
        return false;
    }
    for (uint32_t j = 0; j < n_kv; ++j) {
        axes[j] = cells.is_empty(j) ? llama_relative_pos_empty : cells.pos_get(j);
    }
    std::copy_n(queries, n_queries, axes + n_kv);
    return true;
}

inline uint32_t llama_relative_pos_bin(int32_t query, int32_t key, uint32_t extent) {
    // The signed comparison excludes future keys before the unsigned subtraction.
    return key == llama_relative_pos_empty || query < key ? extent : std::min(uint32_t(query) - uint32_t(key), extent);
}

struct llama_relative_pos_prefix {
    int64_t first = 0;
    int64_t count = 0;

    bool detect(const llama_kv_cells & cells, int64_t n_kv) {
        if (n_kv <= 0 || n_kv > cells.size()) {
            return false;
        }
        first = cells.is_empty(0) ? 0 : cells.pos_get(0);
        uint32_t end = 0;
        while (end < n_kv && !cells.is_empty(end)) {
            if (cells.pos_get(end) != first + end) {
                return false;
            }
            ++end;
        }
        for (uint32_t j = end; j < n_kv; ++j) {
            if (!cells.is_empty(j)) {
                return false;
            }
        }
        count = end;
        return true;
    }

    void fill(int32_t * row, int64_t n_kv, llama_pos query, int32_t extent) const {
        const int64_t last = int64_t(query) - first;
        const int64_t begin = std::clamp(last + 1 - extent, int64_t(0), count);
        const int64_t end   = std::clamp(last + 1,          int64_t(0), count);
        std::fill(row, row + begin, extent);
        for (int64_t j = begin; j < end; ++j) {
            row[j] = int32_t(last - j);
        }
        std::fill(row + end, row + n_kv, extent);
    }
};
