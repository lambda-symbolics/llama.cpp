# Compare sparse attention on query tiles

The fixture compares sparse masked attention against attention over one shared list of K/V cells per tile of eight or sixteen adjacent queries. The tiled arm passes the sorted union through `ggml_flash_attn_ext_rows`. Each query has a mask that restricts attention to its original cells. The fixture does not change model dispatch.

The input has 512 queries, 16 query heads, two K/V heads and 256 values per head. The K/V cache stores Q8_0 blocks. Each query selects 512 four-cell pools and three causal tail cells. The generator chooses the number of shared pools from aggregate Qwen measurements at four depths. A common subset and disjoint private subsets approximate the measured overlap ratio. They do not reproduce the distribution of overlap or reuse across tiles.

Check that the union positions reconstruct all the original rows in ascending order. The GPU comparison checks every output for finiteness and agreement within 0.0005 absolute error. It also checks 24 query/head pairs against an independent CPU calculation. The fixture checks the outputs before and after timing.

Build against the headers and libraries of the pinned Vulkan backend:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iggml/include \
    tests/test-qsa-query-tiles.cpp -L"$LIB_DIR" \
    -lggml-vulkan -lggml -lggml-base -o qsa-tile
LD_LIBRARY_PATH="$LIB_DIR" ./qsa-tile --inputs-only
```

Reserve the GPU before running the fixture without `--inputs-only`. On the RX 7800 XT, set `MESA_VK_DEVICE_SELECT='1002:747e!'`, `GGML_VK_TRY_SPARSE_PREFILL=1` and `GGML_VK_TRY_EARLY_QSA=1`. Keep `GGML_VK_TRY_DIRECT_QSA` unset. Use Vulkan from `d4e7672` for the published comparison.

Each arm gets four warmup runs and 21 measured runs. Submit the arms in alternating order and synchronize after each graph. The median wall time includes graph submission. It excludes CPU construction of the dense mask and union lists, data upload and result readback. The comparison does not isolate a shader stage or estimate the cost of constructing the unions during inference.
