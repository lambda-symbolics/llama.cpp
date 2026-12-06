# Compare paired loads of selected QSA cells

This standalone test compares two ways to fetch already selected Q8_0 K/V rows. The control fetches the cells for each query independently. The paired arm looks for common cells in aligned tiles of two adjacent queries. It stages the first tile in shared memory and loads a second cell from there only if the cell is present in both tiles. Both arms fetch Q8_0 block bytes for two K/V heads. Neither arm changes the row order or fetches cells for a dense union.

The input has one 512-row batch at four depths. The generator approximates the measured average intersections of adjacent pairs: 405, 348, 250 and 266 of the 512 nominated pools at depths 16,384, 32,768, 77,824 and 131,072. The generator uses disjoint private pools and a shared subset for each pair. The rows have up to three causal tail cells and `UINT32_MAX` padding. This construction reproduces the average pair intersection, not the distribution of cell positions in real attention rows.

## Run the comparison

```sh
glslc --target-env=vulkan1.3 -O ggml/src/ggml-vulkan/vulkan-shaders/qsa_paired_tile.comp -o tile.spv
spirv-val --target-env vulkan1.3 tile.spv
c++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test-qsa-paired-tiles.cpp -lvulkan -o tile-test
./tile-test --inputs-only
```

Run `./tile-test tile.spv` after reserving the RX 7800 XT. The test requires host-visible, coherent device-local memory. It compares all tile checksums and output guards with the CPU result for every dispatch. A five-query case also checks an empty row, the incomplete final pair and cells that appear at different offsets in the two tiles.

The GPU timestamps include the search for matches, the shared-memory traffic and the checksum. They exclude upload, readback and the construction of the selected rows. Each arm has ten timed dispatches in repeated control/paired/paired/control order after the first correctness dispatch. The fixture measures the cost of sharing the gathers. It does not execute attention or establish a change in prefill time.

All thirteen cases matched the CPU checksum and guard values on the RX 7800 XT. At 131,072 tokens the two queries in each pair shared 26.0% of their selected cell visits if matches anywhere in the row counted. The fraction in the same 16-, 32- or 64-cell tile was 5.2%, 9.4% or 15.1%. The paired arm took 1.90, 3.38 or 10.06 ms, compared with 1.29, 1.20 or 1.26 ms for the per-query control. We did not add this staging method to the attention graph.