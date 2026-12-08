#include "llama-relative-pos.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

static void require(bool ok) {
    if (!ok) {
        std::abort();
    }
}

static void set_positions(llama_kv_cells & cells, const std::vector<llama_pos> & positions) {
    cells.resize(positions.size());
    for (uint32_t j = 0; j < positions.size(); ++j) {
        if (positions[j] >= 0) {
            cells.pos_set(j, positions[j]);
        }
    }
}

static std::vector<int32_t> reference(const llama_kv_cells & cells, uint32_t n_kv,
        const std::vector<llama_pos> & queries, int32_t extent) {
    std::vector<int32_t> data(size_t(n_kv) * queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            const int64_t d = cells.is_empty(j) ? -1 : int64_t(queries[i]) - cells.pos_get(j);
            data[i*n_kv + j] = d >= 0 && d < extent ? int32_t(d) : extent;
        }
    }
    return data;
}

static std::unique_ptr<int32_t[]> candidate(const llama_kv_cells & cells, uint32_t n_kv,
        const std::vector<llama_pos> & queries, int32_t extent) {
    llama_relative_pos_prefix prefix;
    if (!prefix.detect(cells, n_kv)) {
        return nullptr;
    }
    std::unique_ptr<int32_t[]> data(new int32_t[size_t(n_kv) * queries.size()]);
    for (size_t i = 0; i < queries.size(); ++i) {
        prefix.fill(data.get() + i*n_kv, n_kv, queries[i], extent);
    }
    return data;
}

static void check_axes(const llama_kv_cells & cells, uint32_t n_kv, const std::vector<llama_pos> & queries,
        int32_t extent, const std::vector<int32_t> & expected) {
    std::vector<int32_t> axes(size_t(n_kv) + queries.size());
    require(llama_relative_pos_pack(axes.data(), cells, n_kv, queries.data(), queries.size()));
    for (size_t t = 0; t < queries.size(); ++t) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            require(llama_relative_pos_bin(axes[n_kv + t], axes[j], extent) == uint32_t(expected[t*n_kv + j]));
        }
    }
}

static void check(const std::vector<llama_pos> & positions, uint32_t n_kv, bool eligible) {
    const auto hi = std::numeric_limits<llama_pos>::max();
    const std::vector<llama_pos> queries{std::numeric_limits<llama_pos>::min(), -1, 0, 1, 2,
        9, 10, 11, 12, 13, 14, 15, 1033, 1034, 1035, hi - 3, hi - 2, hi - 1, hi};
    llama_kv_cells cells;
    set_positions(cells, positions);
    for (const int32_t extent : {0, 1, 3, 1024, int32_t(hi)}) {
        const auto got = candidate(cells, n_kv, queries, extent);
        require(bool(got) == eligible);
        if (n_kv > 0 && n_kv <= cells.size()) {
            const auto want = reference(cells, n_kv, queries, extent);
            check_axes(cells, n_kv, queries, extent, want);
            if (eligible) {
                require(std::equal(want.begin(), want.end(), got.get()));
            }
        } else {
            int32_t axes = 42;
            require(!llama_relative_pos_pack(&axes, cells, n_kv, queries.data(), queries.size()));
            require(axes == 42);
        }
    }
}

static void bench(uint32_t n_kv) {
    std::vector<llama_pos> positions(n_kv, -1), queries(256);
    std::iota(positions.begin(), positions.end() - 13, 0);
    std::iota(queries.begin(), queries.end(), n_kv - 13 - queries.size());
    llama_kv_cells cells;
    set_positions(cells, positions);
    const auto want = reference(cells, n_kv, queries, 1024);
    check_axes(cells, n_kv, queries, 1024, want);
    using clock = std::chrono::steady_clock;
    std::vector<double> stock, prefix;
    for (bool fast : {false, true, true, false}) {
        for (int repeat = 0; repeat < 7; ++repeat) {
            const auto t0 = clock::now();
            if (fast) {
                const auto data = candidate(cells, n_kv, queries, 1024);
                const auto t1 = clock::now();
                require(data && std::equal(want.begin(), want.end(), data.get()));
                prefix.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            } else {
                const auto data = reference(cells, n_kv, queries, 1024);
                const auto t1 = clock::now();
                require(data == want);
                stock.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
    }
    const auto median = [](std::vector<double> & v) {
        std::sort(v.begin(), v.end());
        return (v[v.size()/2 - 1] + v[v.size()/2]) / 2;
    };
    std::printf("%u KV cells: stock %.3f ms, prefix %.3f ms\n", n_kv, median(stock), median(prefix));
}

int main(int argc, char ** argv) {
    const auto hi = std::numeric_limits<llama_pos>::max();
    check({0, 1, 2, 3}, 4, true);
    check({10, 11, 12, -1, -1}, 5, true);
    check({-1, -1, -1}, 3, true);
    check({0, 1, -1, 3}, 4, false);
    check({-1, 0, 1, 2}, 4, false);
    check({3, 4, 0, 1}, 4, false);
    check({10, 11, 11, 12}, 4, false);
    check({hi, 1034, 1024, 1, -1, 0, hi - 1024, 1033}, 8, false);
    check({hi - 2, hi - 1, hi, -1}, 4, true);
    check({0, 1, 2, 5}, 3, true);
    check({0, 1}, 0, false);
    check({0, 1}, 3, false);
    llama_kv_cells cells;
    set_positions(cells, {0});
    int32_t axes = 42;
    require(!llama_relative_pos_pack(&axes, cells, 1, nullptr, 0));
    require(axes == 42);
    std::puts("Relative-position matrices and layout checks passed.");
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        bench(65536);
        bench(172288);
    }
    return 0;
}
