# Build paired QSA lists

The fixture checks the merge stage for two adjacent compact attention rows.
Each input row has up to 2,051 ascending, unique cache IDs followed by
`UINT32_MAX` padding. The fixture uses cache depths of at most 176,128 cells.
The output for each pair starts with a count. Each following word contains
the cell ID and two membership bits. The duplicate control stores two words
for a shared ID, one per query. The union stores one word with both bits set.
An odd last query is paired with an empty row.

The test compares both modes against the original rows. It checks order,
membership, padding and a guard after the output. Both modes passed on Intel
Iris Xe, NVIDIA RTX 2000 Ada and AMD Radeon RX 7800 XT. At 131,072 cache cells,
the synthetic case uses 266 common pools out of 512 per pair. The duplicate
merge visits 1,049,344 entries. The union visits 776,704 entries. These are
logical visits, not measurements of bytes read or attention time.

Use a Vulkan SDK with 1.3 headers. Reserve the device and pass the ordinal of the physical device to the test:

```sh
glslc --target-env=vulkan1.3 -O ggml/src/ggml-vulkan/vulkan-shaders/qsa_merge_pair.comp -o pair.spv
spirv-val --target-env vulkan1.3 pair.spv
c++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test-qsa-merge-pair.cpp -lvulkan -o test-qsa-merge-pair
./test-qsa-merge-pair pair.spv 0
```

This standalone test checks list construction. The attention comparison needs the same paired kernel for both modes and a separate control that uses the original compact attention path. Include merge time and the barrier before attention in the end-to-end comparison.
