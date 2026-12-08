# Compare QSA pool keys and selected indices

Generate a small Qwen model with `test-llama-archs` and run the same sequence of batches in two processes. The fixture compares the visible Q8_0 blocks byte for byte and checks the selected pool sets after it removes masked entries and sorts the indices. It lowers top-k to 32 cells so that the test can select a subset of the visible pools.

The fixture checks prefill, one-token appends that complete a pool, incomplete tails, a sequence restore, an interior removal that leaves nonadjacent representatives, a truncated restore, whole-sequence removal and cache clear. The callback forces readback. Use a separate run to measure throughput or prove production shader routes.

Build from the checkout root. Set `BUILD` to an absolute path for a Vulkan build with `LLAMA_BUILD_TESTS=ON` and one visible Vulkan device.

```sh
cmake --build "$BUILD" --target test-llama-archs
mkdir -p fixture
"$BUILD/bin/test-llama-archs" -a qwen4exp -s 2026 -o fixture
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude -Iggml/include \
    tests/test-qsa-sidecar.cpp -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" \
    -l:libllama.so.1 -lggml -lggml-base -o fixture/test-qsa-sidecar
export GGML_VK_TRY_EARLY_QSA=1 LLAMA_TRY_COMPACT_QSA=1
for arm in 0 1; do
    LLAMA_TRY_CONTIGUOUS_QSA_POOL=$arm fixture/test-qsa-sidecar \
        fixture/qwen4exp-moe.gguf "fixture/$arm.ledger" "$arm" || exit 1
done
cmp fixture/0.ledger fixture/1.ledger
```
