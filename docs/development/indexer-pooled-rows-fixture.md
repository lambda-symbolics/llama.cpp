# Read pooled indexer keys from the Q8_0 cache

The standalone fixture compares two paths for one query token with four heads of width 128. The control runs the Vulkan Q8_0 `GET_ROWS` shader and then the BT1 scorer. The candidate runs the same scorer from representative cell IDs and reads the pooled Q8_0 blocks directly. Both paths stage the same keys in FP16 before scoring.

The fixture checks every score against the control and checks the normalized mean square error against an independent FP32 score. It also checks the guard bytes after both outputs and the intermediate gather. The cases at 63, 64, 65 and 43,009 keys use shuffled representatives, repeated cells, a padded row stride and masked dummy cells. For timing at 43,008 keys, the fixture uses a 272-byte row stride and one representative every four cells. Both paths use the same device-local buffers. The control includes the compute barrier after `GET_ROWS`. Timings exclude allocation, host submission and readback.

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

The fixture requires an exclusive GPU window and one visible RADV device with PCI ID `1002:747e`. A fixture gain is not a measurement of decode throughput in the model.

## Check the scheduled graph

Set `GGML_VK_TRY_INDEXER_POOL_CELLS=1` and `GGML_VK_TRY_INDEXER_BT1=1` to try the direct scorer on RDNA3. If the gather result has another consumer or an intervening operation writes to the input cache, Vulkan uses the separate gather and scorer. Prefill with more than one query token also uses the separate operations.

Set `VK_LIB` to the directory of the Vulkan build under test. Set `GGML_LIB` to the directory of the matching ggml libraries. Run these commands in an exclusive GPU window:

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iggml/include \
  tests/test-indexer-pooled-graph.cpp -L"$VK_LIB" -L"$GGML_LIB" \
  -lggml-vulkan -lggml -lggml-base -o test-indexer-pooled-graph
export LD_LIBRARY_PATH="$VK_LIB:$GGML_LIB"
export MESA_VK_DEVICE_SELECT='1002:747e!'
export GGML_VK_TRY_INDEXER_BT1=1 GGML_VK_TRACE_INDEXER_BT1=1
for graph in fused exported alias; do
  for arm in 0 1; do
    GGML_VK_TRY_INDEXER_POOL_CELLS="$arm" \
      ./test-indexer-pooled-graph "$graph" >"$graph-$arm.scores" 2>"$graph-$arm.log"
  done
  cmp "$graph-0.scores" "$graph-1.scores"
done
```

Require `lightning_indexer_bt1_pooled_q8_0` at 43,008 keys in `fused-1.log` and the separate `lightning_indexer_bt1_f32` scorer in the other logs. The graph fixture writes fresh representatives on the GPU and compares scores for fresh and older rows. It also checks the masked dummy and the top key. The `alias` graph overwrites the representative after the gather to check that the scorer reads the snapshot from before that write.
