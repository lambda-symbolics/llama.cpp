# Read pooled indexer keys from the Q8_0 cache

The fixture compares three paths for one query token with four heads of width 128:

1. Gather from the strided Q8_0 cache into F32 and run the BT1 scorer.
2. Run the BT1 scorer on the strided Q8_0 cache using representative cell IDs.
3. Run the BT1 scorer on a contiguous copy of the same Q8_0 blocks in representative order.

All three paths stage the keys in FP16. The fixture checks that the scores match bit for bit and that the top-k sets match. It also checks the guard bytes after the outputs and the gather. It compares all scores to an independent CPU calculation in FP32. If the CPU and GPU top-k sets differ, every differing index must fall within twice the maximum score error of the CPU cutoff.

The cases at 63, 64, 65 and 43,009 keys use shuffled representatives, repeated cells, a padded row stride and masked dummy cells. For timing at 43,008 keys, the strided path uses a 272-byte row stride and one representative every four cells. The packed path uses a 136-byte row stride. The fixture alternates the order of the two Q8_0 paths and measures them for one layer and for 16 layers. The 16 layers use separate buffer ranges and the packed ranges alone contain 89.25 MiB. The timings are per layer and exclude allocation, packing, host submission and readback.

Build from the checkout root against the `ggml-base` library of the pinned build. Set `GGML_LIB` to the directory that contains that library:

```sh
s=ggml/src/ggml-vulkan/vulkan-shaders
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iggml/include \
  tests/test-indexer-pooled-rows.cpp -L"$GGML_LIB" -Wl,-rpath,"$GGML_LIB" \
  -lggml-base -lvulkan -o test-indexer-pooled-rows
for variant in bt1 direct; do
  set --
  if test "$variant" = direct; then set -- -DPOOL_CELLS=1; fi
  glslc --target-env=vulkan1.3 -O -DFLOAT_TYPE=float -DFLOAT_TYPEV4=vec4 \
    -DDATA_A_IQ4_NL=1 -DBT=1 -DWG_SIZE=64 "$@" \
    "$s/lightning_indexer.comp" -o "$variant.spv"
done
glslc --target-env=vulkan1.3 -O -DFLOAT_TYPE=float -DFLOAT_TYPEV4=vec4 \
  -DTEMP_TYPE=FLOAT_TYPE -DDATA_A_Q8_0=1 -DB_TYPE=int -DD_TYPE=float \
  "$s/get_rows_quant.comp" -o gather.spv
for shader in gather.spv bt1.spv direct.spv; do
  spirv-val --target-env vulkan1.3 "$shader"
done
MESA_VK_DEVICE_SELECT='1002:747e!' \
  ./test-indexer-pooled-rows gather.spv bt1.spv direct.spv
```

Run the fixture in an exclusive GPU test window with one visible RADV device with PCI ID `1002:747e`. The fixture measures the scorer, not model decode throughput or the cost of maintaining the packed plane.
