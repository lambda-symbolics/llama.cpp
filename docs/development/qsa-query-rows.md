# Try compact Qwen sparse attention on RDNA3

Set `LLAMA_TRY_COMPACT_QSA=1` to pass ordered cache rows directly from pooled top-k selection to flash attention on supported Qwen4 prefill shapes. Both operations must be supported by the device assigned to the layer. Other shapes use the existing mask path. The Q8_0 cache and the selection budget are unchanged. At the maximum selection capacity of 2,051 rows, the first eligible padded cache depth is 9,216 cells.

## Check the consumer

Build the CPU and Vulkan backends and link `tests/test-qsa-query-rows.cpp` against `ggml`, `ggml-base` and `ggml-cpu`. Run the fixture with `CPU` or `Vulkan0`. Run Vulkan fixtures on a reserved GPU.

The fixture compares the compact op against CPU flash attention with an additive mask. It checks empty selections, padded rows, two streams, 896 queries and a cache of 176,128 cells. The maximum absolute error must be zero on CPU and at most 0.003 on Vulkan. Run `tests/test-qsa-top-k-rows.cpp` separately to compare the ordered rows against the CPU mask.

## Verify dispatch in a model run

Set `GGML_VK_TRACE_QUERY_ROWS=1` in the worker environment. The Vulkan trace goes to stderr even at the default server verbosity. It includes the number of queries, the cache depth and the effective K/V type. Require a dispatch at the intended shape before treating a timing as a measurement of compact attention.