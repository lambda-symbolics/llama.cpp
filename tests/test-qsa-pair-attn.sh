#!/bin/sh
set -eu

# Run from the repository root and pass a directory for the build outputs.
out=$1
mkdir -p "$out"
s=ggml/src/ggml-vulkan/vulkan-shaders
cm1() {
    glslc --target-env=vulkan1.3 -O -I "$s" \
        -DFLOAT16=1 -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 \
        '-DFLOAT_TYPE_MAX=float16_t(65504.0)' -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPEV4=vec4 \
        -DDATA_A_IQ4_NL=1 -DQ_TYPE=float -DD_TYPE=float -DD_TYPEV4=vec4 -DCOOPMAT=1 \
        "$@" "$s/flash_attn_cm1.comp"
}
cm1 -o "$out/control.spv"
cm1 -DFA_PAIRED_QUERY_ROWS=1 -o "$out/paired.spv"
glslc --target-env=vulkan1.3 -O "$s/qsa_merge_pair.comp" -o "$out/pair.spv"
glslc --target-env=vulkan1.3 -O "$s/flash_attn_split_k_reduce.comp" -o "$out/reduce.spv"
glslc --target-env=vulkan1.3 -O -I "$s" -DDATA_A_Q8_0=1 -DD_TYPE=float16_t -DDEQUANT_TRANSPOSE=1 \
    "$s/dequant_q8_0.comp" -o "$out/dequant.spv"
for shader in control paired pair reduce dequant; do
    spirv-val --target-env vulkan1.3 "$out/$shader.spv"
done
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror tests/test-qsa-pair-attn.cpp -lvulkan -o "$out/test-qsa-pair-attn"