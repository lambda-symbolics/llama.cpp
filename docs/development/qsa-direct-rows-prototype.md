# Direct ordered QSA rows prototype

This standalone prototype produces the same index rows as `TOP_K_MASK`
followed by `flash_attn_sparse_compact` for the all-zero keep vector in Qwen
QSA. The shader uses the existing compact index layout. It runs from the
standalone test rather than the engine.

## Interface and bounds

Dispatch one 256-thread workgroup per mask row. Specialization constant 0 is
`KV`, the exact cache length, with `1 <= KV <= 176128`. All offsets and buffer
sizes must fit 32-bit unsigned element indexing. Inputs and output have no
byte offsets or padding.

| Binding | Type | Contiguous shape |
| --- | --- | --- |
| 0 | I32 | TOP_K `[n_top, nem1, nem2, nem3]` |
| 1 | F32 bits | Score `[n_pick, nem1, nem2, nem3]` |
| 2 | I32 | Shared pool indices `[4, n_pick]` |
| 3 | I32 | Tail indices `[3, nem1, nem2, nem3]` |
| 4 | I32 | Compact rows `[n_kv_max, nem1, nem2, nem3]` |

Push constants are five U32 values in this order: `n_top`, `n_pick`,
`n_kv_max`, `nem1`, `nem2`. Dispatch `(nem1, nem2, nem3)`. This bounded trial
assumes `n_top <= 512`. Each row contains unique cell indices in ascending KV
order, followed by `-1`. If capacity is too small, retain the first
`n_kv_max` indices, exactly as in the existing compactor. No count header is
added. For 512 pools and three tails, 2051 entries suffice before deduplication.

A pick contributes four pool cells if the pick is in `[0, n_pick)` and the score
is greater than negative infinity. This includes positive infinity and excludes
NaNs. The shader checks the bits of the score so that subnormals do not depend
on float controls. Tail cells do not depend on scores. The shader discards
indices outside `[0, KV)` and deduplicates all retained cells with atomic OR.

## Shared memory and work

At KV 176128, the bitset has 5504 U32 words, or 22016 bytes (21.5 KiB).
The 256-entry scan adds 1024 bytes. The declared shared allocation is therefore
23040 bytes (22.5 KiB), not just the bitset size. At a 64 KiB LDS budget per
allocation domain, at most two such workgroups fit, before register and wave
limits. A 256-thread group has eight waves with wave32 or four with wave64.
The direct-row shader does not pin a subgroup size. The deployed RADV NAVI32
log reports warp size 64. The legacy compactor uses that device property and
pins 64-thread subgroups, with 16 subgroups in its 1024-thread group. These are
LDS capacity bounds, not measured direct-row occupancy. Driver allocation
granularity, register use and scheduling can lower occupancy.

Per row, the full-length path clears 5504 words, reads 5504 for popcounts,
and reads at most 5504 again to emit ordered set bits. It performs at most
2051 shared atomic ORs, 512 pick/score checks and 2048 pool-cell reads, plus
three tail reads. One 256-entry Hillis-Steele scan takes eight steps. There
are 19 workgroup barrier visits, including initialization and the two barriers
per scan step. Duplicate selections can contend on one word. Output work is
bounded by the compact capacity.

A padded 4096-slot bitonic alternative needs 16384 bytes for cell slots,
or 17408 bytes with the same scan scratch. Three groups fit in a 64 KiB LDS
budget by capacity alone. Sorting 4096 slots takes 78 compare-exchange layers
and 159744 pair comparisons, before unique filtering and prefix compaction.
The bitset uses more LDS and avoids the sort layers. It also avoids writing
and reading the dense F16 mask over all KV positions. These work counts do
not measure GPU time or occupancy.

## Local checks

The standalone test compares a CPU mirror of the shader's bitset, word
partition, scan and emission with the actual CPU `TOP_K_MASK` operation and
a finite-mask ordered scan equivalent to `flash_attn_sparse_compact`. The
CPU test does not execute GLSL or the existing Vulkan compactor.

The fixed test covers KV 176128 and 176127, six rows each, and capacities 0,
17 and 2051. Rows cover empty output, tail-only output, duplicate picks,
overlapping cells, a full 2051-entry output, invalid picks/cells, signed
zeros, subnormals, finite extremes, both infinities, both-sign quiet and
signaling NaNs, and a seeded random row. Exact vector equality includes
truncation, ascending order and the full `-1` suffix.

To build the test, use a CPU build of this base and set `CPU_LIB_DIR` to its
`bin` directory. Compile without `NDEBUG` or fast-math:

```sh
mkdir -p build-qsa-prototype
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iggml/include \
  tests/test-qsa-direct-rows.cpp -L"$CPU_LIB_DIR" \
  -Wl,-rpath,"$CPU_LIB_DIR" -lggml-cpu -lggml-base \
  -o build-qsa-prototype/test-qsa-direct-rows
build-qsa-prototype/test-qsa-direct-rows
glslc --target-env=vulkan1.3 -O \
  ggml/src/ggml-vulkan/vulkan-shaders/qsa_direct_rows.comp \
  -o build-qsa-prototype/qsa_direct_rows.spv
spirv-val --target-env vulkan1.3 build-qsa-prototype/qsa_direct_rows.spv
```

The CPU test, GLSL compilation and SPIR-V validation passed with the CPU
libraries from the pinned base build.

## Optional Vulkan byte check

Compile a separate executable with `QSA_DIRECT_ROWS_VULKAN` to dispatch the
actual direct-row SPIR-V and compare every output byte with the same CPU
oracle. The test also checks 64 guard bytes after the output, including at
zero capacity. It creates a Vulkan 1.3 instance, selects a physical device by
index, checks the workgroup and shared-memory limits, and uses five storage
buffers. Prefer host-visible coherent device-local memory, then fall back to
host-visible coherent memory. Host/compute barriers and a fence cover writes
and readback. Each dispatch has a 60-second fence timeout.

With Vulkan headers on the compiler search path:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -DQSA_DIRECT_ROWS_VULKAN \
  -Iggml/include tests/test-qsa-direct-rows.cpp -L"$CPU_LIB_DIR" \
  -Wl,-rpath,"$CPU_LIB_DIR" -lggml-cpu -lggml-base -lvulkan \
  -o build-qsa-prototype/test-qsa-direct-rows-vulkan
```

Run under the host GPU lock, with the intended device index (default 0):

```sh
build-qsa-prototype/test-qsa-direct-rows-vulkan \
  build-qsa-prototype/qsa_direct_rows.spv 0
```

The fixture prints the selected device name before each dispatch. It uses
six rows, two KV lengths and three capacities, for six dispatches in total.
It is a correctness test, with no timestamp measurements or old-shader
performance comparison. The Vulkan executable compiled locally with warnings
as errors. The host check report confirms all six Vulkan dispatches passed
on the Artix RX 7800 XT. Locally, only the CPU executable was run.

## Bounded shader timing comparison

`tests/test-qsa-direct-rows-timing.cpp` compares direct rows with the original
F16 `top_k_mask.comp` plus subgroup `flash_attn_sparse_compact.comp`. It uses
512 fabricated rows at KV 32768, 131072 and 176128, with 512 distinct live
pools per row, positive finite scores, an all-zero F16 keep vector, four-cell
pools and three tail cells. These timing inputs are separate from the crafted
correctness fixture. Both GPU outputs are checked against independently sorted
CPU cell lists, including 64 output guard bytes, before and after timing.

The fixture matches d4e7672's contiguous buffer shapes and element strides.
The TOP_K_MASK group size is capped at 256. The compact group size is capped
at 1024 and rounded to the device subgroup size. The compact pipeline requires
full subgroups and pins that size, with constants `(group size, subgroup
count)`. For the reported RADV NAVI32 device this is `(1024, 16)` at subgroup
size 64. The executable prints the actual queried values and device name.
The dense F16 mask needs a storage-buffer range of 180355072 bytes at the
largest KV. The fixture checks that limit before allocation.

Buffers, pipelines, descriptors, command buffers, fence and query pool are
allocated before warmup and reused. The dense mask uses unmapped device-local
memory, preferring a non-host-visible type so it does not fill the host-visible
VRAM aperture. Other buffers prefer coherent host-visible device-local memory,
with a coherent host-visible fallback. Memory placement is printed for every
buffer. Results using non-device-local storage need separate interpretation.

Each path gets four warmup runs and 21 measured runs. Submit both paths to
the same compute queue in alternating order and wait on the reused fence
after each path. Timestamp queries cover GPU work, not host submission,
allocation, CPU setup or readback. The baseline includes the compute/transfer
read-write barrier from `ggml_vk_sync_buffers` between mask and compact.
Both paths include that barrier before the final timestamp. The intermediate
baseline timestamp partitions mask-plus-barrier and compact-plus-barrier.
The output reports medians for mask, compact, their combined pair and direct
rows, plus the ratio of pair median to direct median. Timestamp conversion
uses the queue's valid bit count and the device timestamp period.

Build the timing executable and original shaders as follows:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iggml/include \
  tests/test-qsa-direct-rows-timing.cpp -L"$CPU_LIB_DIR" \
  -Wl,-rpath,"$CPU_LIB_DIR" -lggml-base -lvulkan \
  -o build-qsa-prototype/test-qsa-direct-rows-timing
glslc --target-env=vulkan1.3 -O -DMASK_TYPE=uint16_t \
  ggml/src/ggml-vulkan/vulkan-shaders/top_k_mask.comp \
  -o build-qsa-prototype/top_k_mask_f16.spv
glslc --target-env=vulkan1.3 -O -DUSE_SUBGROUPS=1 \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_sparse_compact.comp \
  -o build-qsa-prototype/compact_subgroup.spv
```

Run under the host GPU lock after the crafted correctness check:

```sh
build-qsa-prototype/test-qsa-direct-rows-timing \
  build-qsa-prototype/qsa_direct_rows.spv \
  build-qsa-prototype/top_k_mask_f16.spv \
  build-qsa-prototype/compact_subgroup.spv 0
```

The timing executable compiled locally with warnings as errors. All three
shader variants passed local SPIR-V validation. The timing executable was
not run locally. Repeated fixed inputs and warm caches do not model a whole
prefill or establish a deployment speedup. Model integration is out of scope.
