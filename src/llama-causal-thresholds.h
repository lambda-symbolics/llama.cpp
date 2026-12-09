#pragma once

#include "llama-kv-cells.h"

#include <tuple>

struct llama_causal_position {
    llama_pos pos;
    llama_pos y;
    llama_pos x;

    bool operator<(const llama_causal_position & other) const {
        return std::tie(pos, y, x) < std::tie(other.pos, other.y, other.x);
    }
};

inline llama_causal_position llama_causal_query(const llama_pos * positions, uint32_t n_queries, bool spatial, uint32_t i) {
    return {positions[i], spatial ? positions[size_t(n_queries) + i] : 0,
                          spatial ? positions[2 * size_t(n_queries) + i] : 0};
}

inline bool llama_causal_queries_sorted(const llama_pos * positions, uint32_t n_queries, bool spatial) {
    for (uint32_t i = 1; i < n_queries; ++i) {
        if (llama_causal_query(positions, n_queries, spatial, i) < llama_causal_query(positions, n_queries, spatial, i - 1)) {
            return false;
        }
    }
    return true;
}

// The result for each cell is the first visible query row. The query count marks cells that no query can see.
inline bool llama_causal_thresholds(uint32_t * first, const llama_kv_cells & cells, uint32_t n_kv,
        llama_seq_id seq_id, const llama_pos * positions, uint32_t n_queries, bool spatial) {
    if (!n_kv || n_kv > cells.size() || !n_queries || seq_id < 0 || seq_id >= LLAMA_MAX_SEQ ||
            !llama_causal_queries_sorted(positions, n_queries, spatial)) {
        return false;
    }
    const auto query = [&](uint32_t i) {
        return llama_causal_query(positions, n_queries, spatial, i);
    };
    const auto earliest = query(0);
    const auto latest = query(n_queries - 1);
    for (uint32_t j = 0; j < n_kv; ++j) {
        if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
            first[j] = n_queries;
            continue;
        }
        const auto & ext = cells.ext_get(j);
        const llama_causal_position key{cells.pos_get(j), spatial ? ext.y : 0, spatial ? ext.x : 0};
        if (!(earliest < key)) {
            first[j] = 0;
        } else if (latest < key) {
            first[j] = n_queries;
        } else {
            uint32_t lo = 1;
            uint32_t hi = n_queries - 1;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (query(mid) < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            first[j] = lo;
        }
    }
    return true;
}
