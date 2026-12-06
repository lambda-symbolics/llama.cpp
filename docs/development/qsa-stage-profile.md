# Profile the QSA attention stages in Vulkan

Set `GGML_VK_PROFILE_QSA_STAGES=1` together with `GGML_VK_PERF_LOGGER=1` to add GPU timestamps for the F16 selection mask and the RDNA3 Q8 sparse attention path. The mask sample covers the 512-pick, four-cell pool and three-tail-cell shape. For sparse attention, the output separates K/V staging, mask compaction and attention. The attention sample includes the split-K reduction if one runs.

Each `QSA stage=` line contains the stage name, the number of KV cells, the number of query rows and the time in microseconds. The stage times are already included in the existing graph timing groups. Do not add them to the group totals. Use the same profiling settings for stage comparisons. Take whole-prefill throughput measurements without either profiling flag.
