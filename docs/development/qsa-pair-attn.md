# Compare paired compact attention

The fixture feeds the same sorted compact rows to three arms. The control
uses the original query-row CM1 shader. The two paired arms use the same
CM1 shader variant and differ only in the merge: one keeps duplicates and
the other stores each shared cell once. Each tile has 16 rows, one for each
of the eight heads of each query. The shader applies the membership bits
before computing softmax. It does not load K/V for padded entries. A split
that has no valid keys for a head writes zero weight and zero output for
that head. The three arms use the original split-K reducer.

Each arm runs twice: once on Q8_0 K/V and once on F16 K/V from the original
Q8_0 history conversion. In both formats, the attention shader uses the
wave64 CM1 route at head width 256 and uses F32 for the QK accumulation.
For the full timing, the F16 arms include both history conversions. The
paired arms include the list merge and the barrier before attention. The
attention-only timing starts after both the history and lists are ready.
Neither timing includes readback or CPU work.

Use a Vulkan 1.3 SDK with a compiler that supports KHR cooperative matrices.
Reserve a device that supports the 16 × 16 × 16 F16 matrix operations and
wave64 subgroups. Run these commands from the repository root and pass the
ordinal of the device in place of `0` if needed:

```sh
sh tests/test-qsa-pair-attn.sh build-pair-attn
./build-pair-attn/test-qsa-pair-attn build-pair-attn 0 edge
./build-pair-attn/test-qsa-pair-attn build-pair-attn 0 deep
```

To replay rows captured by `bench/qwen-capture-compact.cpp` in artix-inference,
pass a private row file and the split count reported by the Vulkan trace:

```sh
./build-pair-attn/test-qsa-pair-attn build-pair-attn 0 replay layer-7.rows 1
```

Set `QSA_COMPARE_MERGE` to a second merge SPIR-V file to add an F16 union arm. The two F16 union arms use the same attention pipeline and must return identical output. The `merge` timer includes the list dispatch and the barrier before attention.

The header is `QSA_ROWS_V1 layer queries capacity depth kv_heads` followed by
a newline. The payload contains `queries × capacity` little-endian 32-bit
IDs in query order. Each row has strictly increasing cell IDs followed by
`0xffffffff` padding. The fixture uses synthetic Q/K/V and checks all arms against the same CPU reference before timing them.
The edge cases cover empty splits, identical and disjoint rows, unequal row
lengths, shifted overlap, the last odd query and a separate mask for each
query. The CPU reference uses the original rows and dequantizes Q8_0 cells
independently. The deep case uses 512 queries, 131,072 cache cells and two
KV heads. It checks every output against the control and checks a sample of
queries against the CPU. The visit and tile counts are derived from the
lists. They are not measurements of GPU memory traffic.

## Results on the RX 7800 XT

All 36 edge comparisons passed. The largest absolute error against the CPU
was 0.001315. All six deep comparisons passed. The largest absolute error
against the CPU was 0.000285, and the largest normalized mean squared error
against the original Q8 control was 3.51 × 10⁻⁶.

| K/V format | Original attention | Duplicate attention | Union attention | Original full | Duplicate full | Union full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Q8_0 | 6.017 ms | 6.002 ms | 4.587 ms | 5.916 ms | 6.126 ms | 4.741 ms |
| Staged F16 | 5.135 ms | 5.100 ms | 3.867 ms | 5.959 ms | 6.149 ms | 4.942 ms |

Each median uses 22 samples after four warm-up rounds. The run alternated
the order of the arms. The deep case used one split. The union reduced
logical visits from 1,049,344 to 776,704 and tiles from 16,768 to 12,288.
Pair construction used 4,201,472 bytes. The two F16 histories used
268,435,456 bytes. The lists were synthetic, so these timings do not
establish a gain on a model prompt.