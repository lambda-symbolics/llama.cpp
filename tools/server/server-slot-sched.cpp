#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

static bool cache_mem_available(size_t & bytes) {
#if defined(__linux__)
    std::ifstream input("/proc/meminfo");
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t kib;
        if (fields >> key && key == "MemAvailable:") {
            if (!(fields >> kib >> unit) || unit != "kB" || kib > std::numeric_limits<size_t>::max() / 1024) {
                return false;
            }
            bytes = kib * 1024;
            return true;
        }
    }
#endif
    return false;
}

server_prompt_cache::server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
    this->limit_size = 1024ull * 1024ull * (limit_size_mib < 0 ? 0 : limit_size_mib);
    this->limit_tokens = limit_tokens;
    memory_available = cache_mem_available;
    if (const char * value = std::getenv("LLAMA_CACHE_RAM_RESERVE_MIB")) {
#if defined(__linux__)
        size_t mib = 0;
        const size_t max_mib = std::numeric_limits<size_t>::max() / (1024 * 1024);
        for (const char * p = value; *p; ++p) {
            if (*p < '0' || *p > '9' || mib > (max_mib - (*p - '0')) / 10) {
                throw std::invalid_argument("invalid LLAMA_CACHE_RAM_RESERVE_MIB");
            }
            mib = 10 * mib + (*p - '0');
        }
        if (mib == 0) {
            throw std::invalid_argument("LLAMA_CACHE_RAM_RESERVE_MIB must be positive");
        }
        reserve_bytes = mib * 1024 * 1024;
        this->limit_tokens = 0;
        SRV_INF("prompt cache host reserve: %zu MiB\n", mib);
#else
        throw std::invalid_argument("LLAMA_CACHE_RAM_RESERVE_MIB requires Linux");
#endif
    }
}

bool server_prompt_cache::evict_oldest() {
    const auto it = std::find_if(states.begin(), states.end(), [&](const server_prompt_cache_state & state) {
        return &state != protected_state;
    });
    if (it == states.end()) {
        return false;
    }
    SRV_DBG("evicting LRU prompt cache entry: %zu bytes\n", it->size());
    states.erase(it);
    return true;
}

bool server_prompt_cache::make_room(size_t new_bytes) {
    if (reserve_bytes == 0) {
        return true;
    }
    for (;;) {
        size_t available = 0;
        if (memory_available(available) && available >= reserve_bytes && new_bytes <= available - reserve_bytes) {
            return true;
        }
        // Re-read after each release; shared checkpoints and allocator retention may free no host pages.
        if (!evict_oldest()) {
            return false;
        }
    }
}

void server_prompt_cache::maintain() {
    const int64_t now = ggml_time_us();
    if (reserve_bytes == 0 || (last_pressure_check >= 0 && now - last_pressure_check < 1000000)) {
        return;
    }
    last_pressure_check = now;
    make_room(0);
}

void server_prompt_cache::protect(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) {
    int lcp = 0;
    const auto it = find_better(prompt, tokens_new, lora_new, lcp);
    protected_state = it == states.end() ? nullptr : &*it;
}

void server_prompt_cache::touch(std::list<server_prompt_cache_state>::const_iterator it) {
    states.splice(states.end(), states, it);
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

static bool cache_add_size(size_t & total, size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - total) {
        return false;
    }
    total += bytes;
    return true;
}

static bool cache_prompt_clone_size(const server_prompt & prompt, size_t & bytes) {
    constexpr size_t token_bytes = sizeof(llama_token) + sizeof(server_tokens::prefix_hash);
    if (prompt.tokens.has_mtmd || prompt.tokens.size() > std::numeric_limits<size_t>::max() / token_bytes ||
            !cache_add_size(bytes, prompt.tokens.size() * token_bytes) || !cache_add_size(bytes, 4096)) {
        return false;
    }
    for (const auto & lora : prompt.lora) {
        if (!cache_add_size(bytes, sizeof(lora) + 128) || !cache_add_size(bytes, lora.path.size()) ||
                !cache_add_size(bytes, lora.task_name.size()) || !cache_add_size(bytes, lora.prompt_prefix.size())) {
            return false;
        }
    }
    for (const auto & ckpt : prompt.checkpoints) {
        (void) ckpt;
        if (!cache_add_size(bytes, 128)) {
            return false;
        }
    }
    return true;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, llama_pos pos_min) {
    // Media copies are not sized here. Fail closed before cloning them in reserve mode.
    if (reserve_bytes > 0 && prompt.tokens.has_mtmd) {
        return nullptr;
    }
    // Suppress only identical snapshots, not ancestors or different checkpoint coverage.
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        const bool same_checkpoints = it->prompt.checkpoints == prompt.checkpoints;
        if (cur_lcp_len == (int) prompt.tokens.size() && cur_lcp_len == (int) it->prompt.tokens.size() &&
                same_checkpoints && it->pos_min == pos_min && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    size_t state_size_new = state_size_tgt;
    if (!cache_add_size(state_size_new, state_size_dft)) {
        return nullptr;
    }
    size_t allocation_size = state_size_new;
    // Conservative text/hash and list metadata allowance; checkpoint payloads are shared.
    if (reserve_bytes > 0 && !cache_prompt_clone_size(prompt, allocation_size)) {
        return nullptr;
    }
    for (const auto & ckpt : prompt.checkpoints) {
        if (!cache_add_size(state_size_new, ckpt->size())) {
            return nullptr;
        }
    }

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    if (limit_size > 0) {
        while (size() > limit_size - state_size_new) {
            if (!evict_oldest()) {
                return nullptr;
            }
        }
    }

    if (!make_room(allocation_size)) {
        return nullptr;
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
        states.push_back({
            /*.prompt =*/ {
                /*.tokens      =*/ prompt.tokens.clone(),
                /*.checkpoints =*/ prompt.checkpoints,
                /*.lora        =*/ prompt.lora,
            },
            /*.data   =*/ {
                /*.main =*/ std::move(state_data_tgt),
                /*.drft =*/ std::move(state_data_dft),
            },
            /*.pos_min =*/ pos_min,
        });
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());
        limit_size = std::max<size_t>(1, 0.4*size());
        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));
        update();
        return nullptr;
    }

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const int lcp_base = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);
    const float keep_base = is_empty ? -1.0f : float(lcp_base) / prompt.tokens.size();
    int usable_best = lcp_base;
    lcp = lcp_base;
    auto best = states.cend();
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (it->prompt.tokens.empty() || lora_should_clear_cache(it->prompt.lora, lora_new)) {
            continue;
        }
        const int cur_lcp = it->prompt.tokens.get_common_prefix(tokens_new);
        const float keep = float(cur_lcp) / it->prompt.tokens.size();
        // Preserve the live-slot admission guards, but rank admitted states independently.
        if (cur_lcp <= lcp_base || keep < 0.25f || keep <= keep_base) {
            continue;
        }
        const auto reuse = it->prompt.get_reuse(cur_lcp, tokens_new.size() > (size_t) cur_lcp, n_swa_reuse, it->pos_min);
        // Traversal is LRU to MRU, so equivalent useful matches prefer the most recent hit/save.
        if (reuse.n_past > lcp_base && reuse.n_past >= usable_best) {
            usable_best = reuse.n_past;
            lcp = cur_lcp;
            best = it;
        }
    }
    return best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = protected_state ? std::find_if(states.cbegin(), states.cend(), [&](const server_prompt_cache_state & state) {
        return &state == protected_state;
    }) : find_better(prompt, tokens_new, lora_new, lcp_best);
    if (it_found != states.cend()) {
        lcp_best = it_found->prompt.tokens.get_common_prefix(tokens_new);
    }
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();
        size_t clone_bytes = 0;
        if (reserve_bytes > 0) {
            if (!cache_prompt_clone_size(it_best->prompt, clone_bytes)) {
                return false;
            }
            const auto * previous_protection = protected_state;
            protected_state = &*it_best;
            const bool admitted = make_room(clone_bytes);
            protected_state = previous_protection;
            if (!admitted) {
                return false;
            }
        }
        server_prompt restored;
        try {
            restored = it_best->prompt.clone();
        } catch (const std::bad_alloc &) {
            return false;
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(restored);
        touch(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (size() > limit_size && evict_oldest()) {}
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (reserve_bytes == 0 && limit_tokens > 0) {
        while (n_tokens() > limit_tokens_cur && evict_oldest()) {}
    }
    maintain();

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
