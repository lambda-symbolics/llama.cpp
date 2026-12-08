#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

static void check(bool ok, const char * why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

static void read_tensor(const ggml_tensor * t, void * dst, size_t size, size_t offset = 0) {
    check(t && t->buffer, "tensor has no buffer");
    ggml_backend_tensor_get(t, dst, offset, size);
}

struct capture {
    std::ofstream out;
    std::string step;
    bool sidecar;
    bool failed = false;
    unsigned scores = 0;
    unsigned selections = 0;
    unsigned packed = 0;
    unsigned fragmented = 0;
    std::unordered_map<std::string, std::vector<float>> score;
};

static bool observe(ggml_tensor * t, bool ask, void * opaque) {
    auto & c = *static_cast<capture *>(opaque);
    const std::string name = ggml_get_name(t);
    const bool score = name.rfind("indexer_score-", 0) == 0;
    const bool top = name.rfind("indexer_top_k-", 0) == 0;
    if (ask) {
        return !c.step.empty() && (score || top);
    }
    try {
        if (score) {
            check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "bad score shape");
            const ggml_tensor * k = t->src[1];
            const auto pools = t->ne[0];
            check(k->ne[0] == 128 && k->ne[2] == pools, "bad key shape");
            auto & scores = c.score[name.substr(14)];
            scores.resize(ggml_nelements(t));
            read_tensor(t, scores.data(), ggml_nbytes(t));
            const ggml_tensor * legacy = nullptr;
            const ggml_tensor * gather = k->src[0];
            std::vector<int32_t> cells(pools);
            if (k->type == GGML_TYPE_Q8_0) {
                check(c.sidecar && k->op == GGML_OP_VIEW && ggml_is_contiguous(k), "unexpected packed key input");
                ++c.packed;
            } else {
                check(gather && gather->op == GGML_OP_GET_ROWS, "no legacy representative gather");
                legacy = gather->src[0];
                check(legacy->type == GGML_TYPE_Q8_0 && legacy->ne[0] == 128, "bad representative layout");
                read_tensor(gather->src[1], cells.data(), cells.size()*sizeof(cells[0]));
            }
            const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, 128);
            std::vector<uint8_t> data;
            if (!legacy) {
                data.resize(pools*row_size);
                read_tensor(k, data.data(), data.size());
            } else {
                data.resize(ggml_nbytes(legacy));
                read_tensor(legacy, data.data(), data.size());
            }
            c.out << c.step << ' ' << name << ' ' << pools << ' ' << t->ne[1];
            int32_t prev = -1;
            unsigned visible = 0;
            for (int64_t p = 0; p < pools; ++p) {
                bool live = false;
                for (int64_t q = 0; q < t->ne[1]; ++q) {
                    const float v = scores[q*pools + p];
                    check(std::isfinite(v) || (std::isinf(v) && v < 0), "invalid score");
                    live |= std::isfinite(v);
                }
                if (live) {
                    ++visible;
                    if (legacy && prev >= 0 && cells[p] != prev + 4) {
                        ++c.fragmented;
                    }
                    prev = cells[p];
                    const size_t offset = legacy ? cells[p]*legacy->nb[1] : p*row_size;
                    check(offset <= data.size() && row_size <= data.size() - offset, "representative outside buffer");
                    c.out.write(reinterpret_cast<const char *>(data.data() + offset), row_size);
                }
            }
            c.out << ' ' << visible << '\n';
            ++c.scores;
        } else if (top) {
            check(t->type == GGML_TYPE_I32 && ggml_is_contiguous(t), "bad top-k shape");
            const auto & scores = c.score.at(name.substr(14));
            const auto queries = t->ne[1];
            const int64_t pools = scores.size()/queries;
            const auto stride = t->ne[0];
            std::vector<int32_t> rows(ggml_nelements(t));
            read_tensor(t, rows.data(), ggml_nbytes(t));
            c.out << c.step << ' ' << name;
            for (int64_t q = 0; q < queries; ++q) {
                auto * begin = rows.data() + q*stride;
                auto * end = begin + stride;
                std::sort(begin, end);
                if (q) {
                    c.out << ';';
                }
                for (auto * it = begin; it < end; ++it) {
                    check(*it >= 0 && *it < pools && (it == begin || it[-1] != *it), "invalid top-k row");
                    if (std::isfinite(scores[q*pools + *it])) {
                        c.out << ' ' << *it;
                    }
                }
            }
            c.out << '\n';
            ++c.selections;
        }
        return true;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "%s %s: %s\n", c.step.c_str(), name.c_str(), err.what());
        c.failed = true;
        return false;
    }
}

static void decode(llama_context * ctx, capture & c, const char * label, int first, int count) {
    c.step = label;
    const auto scores = c.scores;
    const auto selections = c.selections;
    auto * batch = llama_batch_ext_init(ctx);
    check(batch != nullptr, "batch allocation failed");
    for (int i = 0; i < count; ++i) {
        const llama_pos pos = first + i;
        check(llama_batch_ext_add_token(batch, 0, 4 + (17*pos + 11) % 103) == i &&
              llama_batch_ext_set_pos(batch, i, &pos) &&
              llama_batch_ext_set_output_logits(batch, i, i == count - 1), "batch setup failed");
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    llama_synchronize(ctx);
    check(rc == 0 && !c.failed && c.scores > scores && c.selections > selections,
          "decode did not produce score and selection captures");
    c.step.clear();
}

int main(int argc, char ** argv) {
    try {
        check(argc == 4, "usage: check-qsa-sidecar MODEL LEDGER 0|1");
        capture c{std::ofstream(argv[2], std::ios::binary), {}, std::strcmp(argv[3], "1") == 0, false, 0, 0, 0, 0, {}};
        check(c.out.good(), "cannot write ledger");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        ggml_backend_dev_t devices[] = { ggml_backend_dev_by_name("Vulkan0"), nullptr };
        check(devices[0] != nullptr, "missing Vulkan0");
        mp.devices = devices;
        llama_model_kv_override overrides[2] = {};
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::strcpy(overrides[0].key, "qwen4exp.attention.indexer.top_k");
        overrides[0].val_i64 = 32;
        mp.kv_overrides = overrides;
        auto * model = llama_model_load_from_file(argv[1], mp);
        check(model != nullptr, "load failed");
        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = 64;
        cp.n_ubatch = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        cp.cb_eval = observe;
        cp.cb_eval_user_data = &c;
        auto * ctx = llama_init_from_model(model, cp);
        check(ctx != nullptr, "context creation failed");
        auto mem = llama_get_memory(ctx);
        decode(ctx, c, "prefill", 0, 47);
        decode(ctx, c, "complete", 47, 1);
        decode(ctx, c, "tail1", 48, 1);
        decode(ctx, c, "tail2", 49, 1);
        decode(ctx, c, "tail3", 50, 1);
        decode(ctx, c, "complete_again", 51, 1);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        check(!state.empty() && llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size(), "save failed");
        decode(ctx, c, "uninterrupted", 52, 18);
        llama_memory_clear(mem, true);
        check(llama_state_seq_set_data(ctx, state.data(), state.size(), 0) == state.size(), "restore failed");
        decode(ctx, c, "restored", 52, 18);
        check(llama_memory_seq_rm(mem, 0, 5, 7), "interior removal failed");
        decode(ctx, c, "fragmented", 70, 8);
        check(c.sidecar || c.fragmented > 0, "no nonadjacent representatives were read");
        check(llama_state_seq_set_data(ctx, state.data(), state.size() - 3, 0) == 0, "truncated restore succeeded");
        check(llama_memory_seq_pos_max(mem, 0) < 0, "failed restore retained cells");
        decode(ctx, c, "after_failed_restore", 0, 35);
        check(llama_memory_seq_rm(mem, 0, -1, -1), "whole sequence removal failed");
        decode(ctx, c, "after_remove", 0, 35);
        llama_memory_clear(mem, false);
        decode(ctx, c, "after_clear", 0, 35);
        check(c.selections == 12 && c.scores == c.selections, "incomplete observation");
        check(c.packed == (c.sidecar ? c.scores : 0), "key routes did not match the arm");
        c.out.close();
        check(c.out.good(), "ledger write failed");
        std::printf("%u score and selection pairs, %u packed inputs, %u representative gaps\n", c.scores, c.packed, c.fragmented);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "%s\n", err.what());
        return 1;
    }
}
