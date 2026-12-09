#include "llama-causal-thresholds.h"

#include <cstdio>
#include <cstdlib>
#include <random>

static void require(bool ok) {
    if (!ok) {
        std::abort();
    }
}

static void set_cell(llama_kv_cells & cells, uint32_t j, llama_pos pos, llama_pos x, llama_pos y,
        llama_seq_id seq) {
    cells.pos_set(j, pos);
    llama_kv_cell_ext ext;
    ext.x = x;
    ext.y = y;
    cells.ext_set(j, ext);
    cells.seq_add(j, seq);
}

static void check(const llama_kv_cells & cells, uint32_t kv, const std::vector<llama_pos> & positions,
        bool spatial) {
    const uint32_t n = positions.size() / (spatial ? 3 : 1);
    std::vector<uint32_t> first(kv, UINT32_MAX);
    require(llama_causal_thresholds(first.data(), cells, kv, 1, positions.data(), n, spatial));
    for (uint32_t j = 0; j < kv; ++j) {
        require(first[j] <= n);
        for (uint32_t i = 0; i < n; ++i) {
            bool visible = !cells.is_empty(j) && cells.seq_has(j, 1);
            if (visible) {
                const auto p0 = cells.pos_get(j);
                const auto p1 = positions[i];
                visible = p0 <= p1;
                if (visible && spatial && p0 == p1) {
                    visible = !cells.ext_get(j).is_2d_gt(positions[2 * n + i], positions[n + i]);
                }
            }
            require(visible == (first[j] <= i));
        }
    }
}

static void check_rejected(const llama_kv_cells & cells) {
    const llama_pos descending[] = {7, 6};
    const llama_pos descending_y[] = {7, 7, 1, 0, 0, 1};
    const llama_pos descending_x[] = {7, 7, 0, 0, 1, 0};
    std::vector<uint32_t> first(cells.size(), UINT32_MAX);
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), 1, descending, 2, false));
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), 1, descending_y, 2, true));
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), 1, descending_x, 2, true));
    require(!llama_causal_thresholds(first.data(), cells, 0, 1, descending, 1, false));
    require(!llama_causal_thresholds(first.data(), cells, cells.size() + 1, 1, descending, 1, false));
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), -1, descending, 1, false));
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), LLAMA_MAX_SEQ, descending, 1, false));
    require(!llama_causal_thresholds(first.data(), cells, cells.size(), 1, nullptr, 0, false));
    require(std::all_of(first.begin(), first.end(), [](uint32_t row) { return row == UINT32_MAX; }));
}

int main() {
    llama_kv_cells cells;
    cells.resize(35);
    set_cell(cells, 0, 8, 0, 0, 1);
    set_cell(cells, 2, 4, 0, 0, 0);
    set_cell(cells, 3, 5, 1, 0, 1);
    set_cell(cells, 7, 5, 0, 1, 1);
    set_cell(cells, 9, 5, 0, 0, 0);
    cells.seq_add(9, 1);
    set_cell(cells, 17, 5, 5, -1, 1);
    set_cell(cells, 31, INT32_MAX, 0, 0, 1);
    check(cells, 35, {3, 4, 5, 5, 6, 8, INT32_MAX}, false);
    check(cells, 32, {INT32_MIN}, false);
    check(cells, 35, {4, 5, 5, 5, 5, 8, 0, -1, 0, 0, 1, 0, 0, 5, 0, 1, 0, 0}, true);
    check_rejected(cells);

    std::mt19937 rng(4811);
    for (int rep = 0; rep < 40; ++rep) {
        const uint32_t n = 1 + rng() % 129;
        const uint32_t kv = 1 + rng() % 521;
        cells.resize(kv);
        cells.reset();
        for (uint32_t j = 0; j < kv; ++j) {
            if (rng() % 4) {
                const auto p = llama_pos(rng() % 19);
                const auto x = llama_pos(rng() % 7) - 3;
                const auto y = llama_pos(rng() % 7) - 3;
                set_cell(cells, j, p, x, y, rng() % 2);
            }
        }
        std::vector<std::tuple<llama_pos, llama_pos, llama_pos>> queries(n);
        for (auto & [p, y, x] : queries) {
            p = rng() % 19;
            y = llama_pos(rng() % 7) - 3;
            x = llama_pos(rng() % 7) - 3;
        }
        std::sort(queries.begin(), queries.end());
        std::vector<llama_pos> positions(3 * n);
        for (uint32_t i = 0; i < n; ++i) {
            std::tie(positions[i], positions[n + i], positions[2 * n + i]) = queries[i];
        }
        check(cells, kv, positions, true);
        positions.resize(n);
        check(cells, kv, positions, false);
    }
    std::puts("Causal thresholds matched the dense mask.");
}
