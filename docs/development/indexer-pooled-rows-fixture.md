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
