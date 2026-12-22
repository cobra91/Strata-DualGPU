// Host-only Muse sampling and speculative verification. Delegates penalty,
// deterministic sampling, and prefix verify to glimmer_spec_ctrl.hpp.
#pragma once

#include "../glimmer_kv_ledger.hpp"
#include "../glimmer_spec_ctrl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::museglimmer {

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

inline strata::glimmer::spec::SamplingConfig to_spec_config(const Sampling& s) noexcept {
    strata::glimmer::spec::SamplingConfig cfg;
    cfg.temperature = s.temperature;
    cfg.top_k = s.top_k;
    cfg.top_p = s.top_p;
    cfg.min_p = s.min_p;
    cfg.seed = static_cast<uint64_t>(s.seed);
    cfg.penalty_repeat = s.repeat;
    cfg.penalty_freq = s.freq;
    cfg.penalty_present = s.present;
    cfg.penalty_last_n = s.last_n;
    return cfg;
}

inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist) {
    const auto cfg = to_spec_config(s);
    if (lg.empty() || !cfg.penalties_active()) return;
    strata::glimmer::spec::SlidingPenaltyWindow pen;
    pen.reset(cfg, static_cast<int>(lg.size()));
    const size_t from = (s.last_n < 0 || static_cast<size_t>(s.last_n) >= hist.size())
        ? 0
        : hist.size() - static_cast<size_t>(s.last_n);
    for (size_t i = from; i < hist.size(); ++i) pen.push_token(hist[i]);
    pen.apply_to_row(lg.data(), static_cast<int>(lg.size()));
}

inline constexpr int draft_tokens_budget(int max_drafts, int remaining_tokens, int context_room) noexcept {
    return strata::glimmer::spec::draft_tokens_budget(max_drafts, remaining_tokens, context_room);
}

/// Host sampler: penalties, greedy at temperature <= 0, else top-k / min-p / top-p (full vocab when top_k <= 0),
/// drawn with the request's seed. Returns -1 if logits are empty.
inline int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (lg.empty()) return -1;
    apply_penalties(lg, s, hist);
    const auto cfg = to_spec_config(s);
    return strata::glimmer::spec::sample_row_deterministic(
        lg.data(), static_cast<int>(lg.size()), cfg, rng);
}

// ids[0] is an already emitted anchor and is included in history.
// scores[j] predicts ids[j+1]. Each visited row samples from the target,
// regardless of the draft distribution. A miss is the next anchor, not a
// reason to sample that row again. Never consume RNG past a miss or EOS.
struct VerifiedPrefix {
    int keep = 1;
    int pending = -1;
};

inline VerifiedPrefix verify_prefix(const std::vector<int>& ids, const float* scores, int vocab,
                                    const Sampling& sampling, const std::vector<int32_t>& history,
                                    std::mt19937_64& rng, int eos, int eot = -1) {
    const auto cfg = to_spec_config(sampling);
    const auto res = strata::glimmer::spec::verify_prefix_simple(
        ids, scores, vocab, cfg, history, rng, eos, eot);
    return VerifiedPrefix{res.keep, res.pending};
}

// A speculative write can evict old rows even when none of the proposals
// survive. Delegates ring math to strata::glimmer::kv::DraftRingState.
struct DraftSpan {
    int end = 0;
    int written = 0;

    void record(int exclusive_end) {
        strata::glimmer::kv::DraftRingState st;
        st.end = end;
        st.written = written;
        st.record_write(exclusive_end, 0);
        written = static_cast<int>(st.written);
    }

    int required_oldest(int target_oldest, int first_query, int window, int ring) const {
        strata::glimmer::kv::DraftRingState st;
        st.end = end;
        st.written = written;
        return static_cast<int>(st.required_oldest(target_oldest, first_query, window, ring));
    }

    // Prefill only projects target features into the draft ring. The first
    // draft attention query comes after the entire new prompt, so the
    // prompt suffix may refill rows that were lost to mask writes.
    int rewind(int prefix, int first_query, int window, int ring) {
        strata::glimmer::kv::DraftRingState st;
        st.end = end;
        st.written = written;
        const int next = static_cast<int>(st.rewind_prefix(prefix, first_query, window, ring));
        end = static_cast<int>(st.end);
        written = static_cast<int>(st.written);
        return next;
    }
};

}  // namespace strata::museglimmer
