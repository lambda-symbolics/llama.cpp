# Direct ordered QSA rows prototype

This model-free producer replaces the result of `TOP_K_MASK` followed by
`flash_attn_sparse_compact` for Qwen QSA's all-zero keep vector. It uses the
existing compact index layout. It is not registered in the shader generator,
backend or model graph. The scoped BN16 trial is in a separate worktree.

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

A pick outside `[0, n_pick)` contributes nothing. Its score must be greater
than negative infinity. Positive infinity is live, negative infinity and all
NaNs are not. The bit test also handles subnormals without float controls.
Each live pick contributes its four valid pool cells. Each tail cell is
independent of scores. Cell indices outside `[0, KV)` contribute nothing.
Atomic OR deduplicates repeated picks, pool overlaps and pool/tail overlaps.
The last word cannot contain a bit beyond KV because every insertion is
range-checked.

## Shared memory and work

At KV 176128, the bitset has 5504 U32 words, or 22016 bytes (21.5 KiB).
The 256-entry scan adds 1024 bytes. The declared shared allocation is therefore
23040 bytes (22.5 KiB), not just the bitset size. At a 64 KiB LDS budget per
allocation domain, at most two such workgroups fit, before register and wave
limits. A group has eight wave32 waves. This is an LDS capacity bound, not a
measured RDNA3 occupancy result. Driver allocation granularity, register use
and scheduling can lower occupancy.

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
The bitset uses more LDS but avoids those sort layers. Neither GPU time nor
occupancy was measured. The bitset also avoids writing and reading the dense
F16 mask over all KV positions. These work counts do not establish a speedup.

## Local checks

The standalone test compares a CPU mirror of the shader's bitset, word
partition, scan and emission with the actual CPU `TOP_K_MASK` operation and
a finite-mask ordered scan equivalent to `flash_attn_sparse_compact`. The
GLSL shader and the existing Vulkan compactor were not executed.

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

The local CPU test, GLSL compilation and SPIR-V validation passed. The CPU
libraries came from the existing CPU-only build with unchanged d4e7672 GGML
sources. No model was loaded. No graph integration, Vulkan pipeline creation,
GPU dispatch, timing, remote access or deployment was performed.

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
as errors. Only the CPU executable was run locally. No Vulkan instance was
created locally and the Vulkan output-byte check has not yet run.
