// Host-only speculative decoding controller, variable-width tree planning,
// unified greedy/ZE/Leviathan verification, and sliding penalty window.
// Zero GPU header dependencies; reusable by CUDA, HIP, and CPU test adapters.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::spec {

inline constexpr float kGreedyTempEps = 1e-5f;
inline constexpr uint64_t kDefaultSeed = 42ULL;

enum class VerifyMode {
    Greedy,
    ExactZe,
    Leviathan,
};

struct SamplingConfig {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;  // 0 selects kDefaultSeed
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;  // 0 disables; < 0 uses full history window
    int pen_from = -1;
    bool ignore_eos = false;
    bool penalty_counts_prompt = false;

    constexpr bool is_greedy() const noexcept {
        return !(temperature >= kGreedyTempEps);
    }

    constexpr bool penalties_active() const noexcept {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }

    constexpr bool needs_logits() const noexcept {
        return temperature > 0.0f || penalty_repeat != 1.0f ||
               penalty_freq != 0.0f || penalty_present != 0.0f;
    }

    constexpr uint64_t effective_seed() const noexcept {
        return seed != 0 ? seed : kDefaultSeed;
    }
};

inline void validate_penalties(const SamplingConfig& cfg) {
    if (!std::isfinite(cfg.penalty_repeat) || cfg.penalty_repeat <= 0.0f) {
        throw std::invalid_argument("penalty_repeat must be finite and > 0");
    }
    if (!std::isfinite(cfg.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(cfg.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
}

inline constexpr int draft_tokens_budget(int max_drafts, int remaining_tokens,
                                         int context_room) noexcept {
    const int total_allowed = remaining_tokens < context_room ? remaining_tokens : context_room;
    if (max_drafts <= 0 || total_allowed <= 1) return 0;
    return max_drafts < (total_allowed - 1) ? max_drafts : (total_allowed - 1);
}

// Compact 12-byte reduction record matching on-device greedy verify layouts.
struct GreedyRow {
    float score = 0.0f;
    int32_t id = -1;
    int32_t nonfinite = 0;
};

static_assert(sizeof(GreedyRow) == 12, "GreedyRow must remain compact 12 bytes/row");

// Exact lossless IEEE-754 argmax merge:
// - Any NaN, +Inf, or -Inf poisons the row (nonfinite = 1, id = -1).
// - Ties (including -0.0f == +0.0f) strictly pick the lowest token index.
inline constexpr GreedyRow greedy_merge(GreedyRow a, GreedyRow b) noexcept {
    if (a.nonfinite | b.nonfinite) return {0.0f, -1, 1};
    if (a.id < 0) return b;
    if (b.id < 0) return a;
    if (b.score > a.score || (b.score == a.score && b.id < a.id)) return b;
    return a;
}

inline GreedyRow reduce_greedy_row(const float* row, int vocab) noexcept {
    if (!row || vocab <= 0) return {0.0f, -1, 0};
    GreedyRow best{0.0f, -1, 0};
    for (int i = 0; i < vocab; ++i) {
        const float x = row[i];
        const GreedyRow v = std::isfinite(x) ? GreedyRow{x, i, 0} : GreedyRow{0.0f, -1, 1};
        best = greedy_merge(best, v);
    }
    return best;
}

// Sparse penalty entry suitable for device-side sparse penalty kernels.
struct SparsePenaltyEntry {
    int32_t row = 0;
    int32_t token_id = 0;
    int32_t count = 0;
};

// Single sliding penalty window shared by CUDA, HIP, and CPU adapters.
// Maintains O(1) incremental token frequencies over the active last_n window.
class SlidingPenaltyWindow {
public:
    void reset(const SamplingConfig& cfg, int vocab_size) {
        cfg_ = cfg;
        vocab_size_ = vocab_size;
        hist_.clear();
        counts_.clear();
        win_start_ = 0;
        if (cfg_.penalties_active()) {
            validate_penalties(cfg_);
        }
    }

    void init_from_prompt(const std::vector<int32_t>& prompt_ids,
                          const SamplingConfig& cfg, int vocab_size,
                          const std::vector<int32_t>* prompt_override = nullptr) {
        reset(cfg, vocab_size);
        if (!cfg_.penalties_active()) return;
        const std::vector<int32_t>& src =
            (prompt_override != nullptr && !prompt_override->empty()) ? *prompt_override : prompt_ids;
        if (cfg_.pen_from >= 0) {
            if (static_cast<size_t>(cfg_.pen_from) > src.size()) {
                throw std::invalid_argument("pen_from exceeds prompt length");
            }
            for (size_t i = static_cast<size_t>(cfg_.pen_from); i < src.size(); ++i) {
                push_token(src[i]);
            }
        } else if (cfg_.penalty_counts_prompt) {
            for (int32_t id : src) push_token(id);
        } else if (!prompt_ids.empty()) {
            push_token(prompt_ids.back());
        }
    }

    void push_token(int32_t id) {
        if (!cfg_.penalties_active()) return;
        hist_.push_back(id);
        if (id >= 0 && id < vocab_size_) {
            ++counts_[id];
        }
        evict_excess();
    }

    bool active() const noexcept { return cfg_.penalties_active(); }
    int vocab_size() const noexcept { return vocab_size_; }
    size_t history_size() const noexcept { return hist_.size(); }
    size_t window_size() const noexcept { return hist_.size() - win_start_; }
    const std::vector<int32_t>& history() const noexcept { return hist_; }

    int32_t count_of(int32_t id) const noexcept {
        auto it = counts_.find(id);
        return it == counts_.end() ? 0 : it->second;
    }

    // Apply exact repeat/frequency/presence penalties in place.
    // Formula matches both CUDA k_apply_penalties_sparse and HIP apply_penalties.
    static void apply_entry(float& v, int32_t count, float repeat,
                            float freq, float present) noexcept {
        if (count <= 0) return;
        if (repeat != 1.0f) v = (v > 0.0f) ? (v / repeat) : (v * repeat);
        v -= static_cast<float>(count) * freq + present;
    }

    void apply_to_row(float* logits, int vocab) const noexcept {
        if (!active() || !logits || vocab <= 0) return;
        const int lim = std::min(vocab, vocab_size_);
        for (const auto& kv : counts_) {
            if (kv.first >= 0 && kv.first < lim && kv.second > 0) {
                apply_entry(logits[kv.first], kv.second,
                            cfg_.penalty_repeat, cfg_.penalty_freq, cfg_.penalty_present);
            }
        }
    }

    // Apply penalties for speculative verify row `row_offset` as if
    // extra_draft[1..row_offset] had been appended after the committed history.
    // Does not mutate the committed window.
    void apply_speculative_row(int row_offset, const int32_t* extra_draft,
                               int draft_len, float* logits, int vocab) const {
        if (!active() || !logits || vocab <= 0) return;
        if (row_offset <= 0 || extra_draft == nullptr || draft_len <= 1) {
            apply_to_row(logits, vocab);
            return;
        }
        const int steps = std::min(row_offset, draft_len - 1);
        std::unordered_map<int32_t, int32_t> tmp = counts_;
        size_t ws = win_start_;
        const size_t base_end = hist_.size();
        auto elem_at = [&](size_t idx) -> int32_t {
            return idx < base_end ? hist_[idx] : extra_draft[1 + (idx - base_end)];
        };
        size_t we = base_end;
        for (int r = 0; r < steps; ++r) {
            const int32_t push_id = elem_at(we++);
            if (push_id >= 0 && push_id < vocab_size_) ++tmp[push_id];
            if (cfg_.penalty_last_n > 0 && (we - ws) > static_cast<size_t>(cfg_.penalty_last_n)) {
                const int32_t pop_id = elem_at(ws++);
                if (pop_id >= 0 && pop_id < vocab_size_) {
                    auto it = tmp.find(pop_id);
                    if (it != tmp.end() && --it->second <= 0) tmp.erase(it);
                }
            }
        }
        const int lim = std::min(vocab, vocab_size_);
        for (const auto& kv : tmp) {
            if (kv.first >= 0 && kv.first < lim && kv.second > 0) {
                apply_entry(logits[kv.first], kv.second,
                            cfg_.penalty_repeat, cfg_.penalty_freq, cfg_.penalty_present);
            }
        }
    }

    // Build sparse (row, token_id, count) entries for batch/GPU kernels across n_rows.
    void build_sparse_entries(int base_row, int n_rows, const int32_t* extra_draft,
                              std::vector<SparsePenaltyEntry>& out) const {
        out.clear();
        if (!active() || n_rows <= 0) return;
        std::unordered_map<int32_t, int32_t> tmp = counts_;
        size_t ws = win_start_;
        const size_t base_end = hist_.size();
        auto elem_at = [&](size_t idx) -> int32_t {
            return idx < base_end ? hist_[idx] : extra_draft[1 + (idx - base_end)];
        };
        size_t we = base_end;
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(we++);
                if (push_id >= 0 && push_id < vocab_size_) ++tmp[push_id];
                if (cfg_.penalty_last_n > 0 && (we - ws) > static_cast<size_t>(cfg_.penalty_last_n)) {
                    const int32_t pop_id = elem_at(ws++);
                    if (pop_id >= 0 && pop_id < vocab_size_) {
                        auto it = tmp.find(pop_id);
                        if (it != tmp.end() && --it->second <= 0) tmp.erase(it);
                    }
                }
            }
            for (const auto& kv : tmp) {
                if (kv.second > 0) {
                    out.push_back({base_row + r, kv.first, kv.second});
                }
            }
        }
    }

private:
    void evict_excess() {
        if (cfg_.penalty_last_n <= 0) return;
        const size_t cap = static_cast<size_t>(cfg_.penalty_last_n);
        while ((hist_.size() - win_start_) > cap) {
            const int32_t pop_id = hist_[win_start_++];
            if (pop_id >= 0 && pop_id < vocab_size_) {
                auto it = counts_.find(pop_id);
                if (it != counts_.end() && --it->second <= 0) counts_.erase(it);
            }
        }
    }

    SamplingConfig cfg_{};
    int vocab_size_ = 0;
    std::vector<int32_t> hist_;
    std::unordered_map<int32_t, int32_t> counts_;
    size_t win_start_ = 0;
};

// Candidate entry for tree branching and Leviathan proposal distributions.
struct DraftCand {
    int32_t id = -1;
    float score = 0.0f;
    float q = 0.0f;
};

// Variable-width speculative verify topology (supports chain and tree for any M >= 1).
struct DraftTree {
    int n_nodes = 0;
    std::vector<int32_t> token_ids;
    std::vector<int32_t> parent;         // parent[0] == -1; 0 <= parent[i] < i
    std::vector<int32_t> depth;          // depth[0] == 0; depth[i] == depth[parent[i]] + 1
    std::vector<uint64_t> ancestor_mask; // populated when n_nodes <= 64
    bool is_chain = true;

    bool is_valid() const noexcept {
        if (n_nodes < 1) return false;
        if (token_ids.size() != static_cast<size_t>(n_nodes) ||
            parent.size() != static_cast<size_t>(n_nodes) ||
            depth.size() != static_cast<size_t>(n_nodes)) {
            return false;
        }
        if (parent[0] != -1 || depth[0] != 0) return false;
        const bool use_mask = (n_nodes <= 64);
        if (use_mask && ancestor_mask.size() != static_cast<size_t>(n_nodes)) return false;
        if (use_mask && ancestor_mask[0] != 1ULL) return false;
        for (int i = 1; i < n_nodes; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= i) return false;
            if (depth[i] != depth[p] + 1) return false;
            if (use_mask && ancestor_mask[i] != (ancestor_mask[p] | (1ULL << i))) return false;
        }
        return true;
    }

    static DraftTree make_chain(const int32_t* ids, int n) {
        if (!ids || n < 1) {
            throw std::invalid_argument("DraftTree::make_chain requires n >= 1");
        }
        DraftTree t;
        t.n_nodes = n;
        t.token_ids.assign(ids, ids + n);
        t.parent.resize(static_cast<size_t>(n));
        t.depth.resize(static_cast<size_t>(n));
        if (n <= 64) t.ancestor_mask.resize(static_cast<size_t>(n));
        t.parent[0] = -1;
        t.depth[0] = 0;
        if (n <= 64) t.ancestor_mask[0] = 1ULL;
        for (int i = 1; i < n; ++i) {
            t.parent[i] = i - 1;
            t.depth[i] = i;
            if (n <= 64) t.ancestor_mask[i] = t.ancestor_mask[i - 1] | (1ULL << i);
        }
        t.is_chain = true;
        return t;
    }

    static DraftTree make_chain(const std::vector<int32_t>& ids) {
        return make_chain(ids.data(), static_cast<int>(ids.size()));
    }

    static DraftTree from_parents(const std::vector<int32_t>& ids,
                                  const std::vector<int32_t>& parents) {
        if (ids.empty() || ids.size() != parents.size()) {
            throw std::invalid_argument("DraftTree::from_parents size mismatch");
        }
        const int n = static_cast<int>(ids.size());
        if (parents[0] != -1) {
            throw std::invalid_argument("DraftTree root parent must be -1");
        }
        DraftTree t;
        t.n_nodes = n;
        t.token_ids = ids;
        t.parent = parents;
        t.depth.resize(static_cast<size_t>(n), 0);
        if (n <= 64) {
            t.ancestor_mask.resize(static_cast<size_t>(n), 0ULL);
            t.ancestor_mask[0] = 1ULL;
        }
        bool chain = true;
        for (int i = 1; i < n; ++i) {
            const int p = parents[i];
            if (p < 0 || p >= i) {
                throw std::invalid_argument("DraftTree parent must satisfy 0 <= parent[i] < i");
            }
            t.depth[i] = t.depth[p] + 1;
            if (n <= 64) t.ancestor_mask[i] = t.ancestor_mask[p] | (1ULL << i);
            if (p != i - 1) chain = false;
        }
        t.is_chain = chain;
        return t;
    }

    // Build a deterministic topologically sorted branching tree for any target size max_nodes.
    // Root 0 is main_draft[0]. For each level 0..branch_levels-1 along the main spine,
    // attaches the primary draft token plus the best distinct alternative candidate.
    // Remaining slots extend the main chain.
    static DraftTree make_branching_tree(const std::vector<int32_t>& main_draft,
                                         const std::vector<std::vector<DraftCand>>& alt_cands,
                                         int vocab_size,
                                         int branch_levels = 2,
                                         int max_nodes = 0) {
        if (main_draft.empty()) {
            throw std::invalid_argument("make_branching_tree requires non-empty main_draft");
        }
        const int n_total = max_nodes > 0
            ? std::min(max_nodes, static_cast<int>(main_draft.size()))
            : static_cast<int>(main_draft.size());
        if (n_total <= 2 || branch_levels <= 0) {
            return make_chain(main_draft.data(), n_total);
        }
        DraftTree t;
        t.token_ids.reserve(static_cast<size_t>(n_total));
        t.parent.reserve(static_cast<size_t>(n_total));
        t.depth.reserve(static_cast<size_t>(n_total));
        const bool use_mask = (n_total <= 64);
        if (use_mask) t.ancestor_mask.reserve(static_cast<size_t>(n_total));

        t.token_ids.push_back(main_draft[0]);
        t.parent.push_back(-1);
        t.depth.push_back(0);
        if (use_mask) t.ancestor_mask.push_back(1ULL);

        auto add_node = [&](int par, int32_t tok) -> int {
            const int idx = static_cast<int>(t.token_ids.size());
            t.token_ids.push_back(tok);
            t.parent.push_back(par);
            t.depth.push_back(t.depth[par] + 1);
            if (use_mask) t.ancestor_mask.push_back(t.ancestor_mask[par] | (1ULL << idx));
            return idx;
        };

        int spine = 0;
        bool branched = false;
        const int levels = std::min(branch_levels, n_total - 1);
        for (int lv = 0; lv < levels && static_cast<int>(t.token_ids.size()) < n_total; ++lv) {
            const int src_d = std::min(static_cast<int>(main_draft.size()) - 1, lv + 1);
            const int32_t primary_tok = main_draft[static_cast<size_t>(src_d)];
            const int next_spine = add_node(spine, primary_tok);
            if (static_cast<int>(t.token_ids.size()) < n_total) {
                int32_t alt_tok = primary_tok;
                if (static_cast<size_t>(lv) < alt_cands.size()) {
                    for (const auto& c : alt_cands[static_cast<size_t>(lv)]) {
                        if (c.id >= 0 && c.id < vocab_size && c.id != primary_tok) {
                            alt_tok = c.id;
                            break;
                        }
                    }
                }
                add_node(spine, alt_tok);
                branched = true;
            }
            spine = next_spine;
        }
        while (static_cast<int>(t.token_ids.size()) < n_total) {
            const int src_d = std::min(static_cast<int>(main_draft.size()) - 1,
                                       t.depth[spine] + 1);
            spine = add_node(spine, main_draft[static_cast<size_t>(src_d)]);
        }
        t.n_nodes = static_cast<int>(t.token_ids.size());
        t.is_chain = !branched;
        return t;
    }
};

struct TreeWalkResult {
    int accepted = 0;
    int path_len = 1;
    int32_t bonus_token = -1;
    std::vector<int32_t> path;             // invariant: path[i] >= i and strictly increasing
    std::vector<int32_t> committed_tokens; // draft[path[1..accepted]] (+ bonus_token if valid)
    bool saw_nonfinite = false;
};

// Walk a verified tree starting at root 0, stopping at first mismatch or nonfinite row.
// Guarantees the forward in-place compaction invariant: path[i] >= i for every i.
inline TreeWalkResult walk_tree(const DraftTree& tree, const int32_t* verified_ids,
                                const uint8_t* nonfinite_flags = nullptr) {
    TreeWalkResult res;
    if (!tree.is_valid() || !verified_ids) {
        res.saw_nonfinite = true;
        return res;
    }
    res.path.reserve(static_cast<size_t>(tree.n_nodes));
    res.path.push_back(0);
    int u = 0;
    while (static_cast<int>(res.path.size()) < tree.n_nodes) {
        if ((nonfinite_flags && nonfinite_flags[u]) || verified_ids[u] < 0) {
            res.saw_nonfinite = true;
            res.bonus_token = -1;
            break;
        }
        const int32_t next_tok = verified_ids[u];
        int match_child = -1;
        for (int c = u + 1; c < tree.n_nodes; ++c) {
            if (tree.parent[c] == u && tree.token_ids[c] == next_tok) {
                match_child = c;
                break;
            }
        }
        if (match_child < 0) {
            res.bonus_token = next_tok;
            break;
        }
        res.path.push_back(match_child);
        u = match_child;
    }
    if (!res.saw_nonfinite && static_cast<int>(res.path.size()) == tree.n_nodes) {
        if ((nonfinite_flags && nonfinite_flags[u]) || verified_ids[u] < 0) {
            res.saw_nonfinite = true;
            res.bonus_token = -1;
        } else {
            res.bonus_token = verified_ids[u];
        }
    }
    res.path_len = static_cast<int>(res.path.size());
    res.accepted = res.path_len - 1;
    res.committed_tokens.reserve(static_cast<size_t>(res.path_len));
    for (int i = 1; i < res.path_len; ++i) {
        res.committed_tokens.push_back(tree.token_ids[res.path[static_cast<size_t>(i)]]);
    }
    if (!res.saw_nonfinite && res.bonus_token >= 0) {
        res.committed_tokens.push_back(res.bonus_token);
    }
    return res;
}

// Forward in-place compaction of contiguous rows using path[i] >= i invariant.
template <typename T>
inline void compact_rows_inplace(T* rows, size_t row_stride, const std::vector<int32_t>& path) {
    if (!rows || row_stride == 0 || path.size() <= 1) return;
    int32_t prev = -1;
    for (size_t i = 0; i < path.size(); ++i) {
        const int32_t src = path[i];
        if (src < static_cast<int32_t>(i) || src <= prev) {
            throw std::logic_error("compact_rows_inplace requires strictly increasing path[i] >= i");
        }
        prev = src;
        if (static_cast<size_t>(src) != i) {
            std::copy_n(rows + static_cast<size_t>(src) * row_stride,
                        row_stride,
                        rows + i * row_stride);
        }
    }
}

// Deterministic SplitMix64 uniform draw in (0, 1] matching CUDA k_verify_exp_race.
inline double ze_exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) noexcept {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

namespace detail {

struct RankedCand {
    int32_t id = 0;
    float logit = 0.0f;
    double weight = 0.0;
};

inline bool build_target_support(const float* logits, int vocab, const SamplingConfig& cfg,
                                 std::vector<RankedCand>& out, bool& out_nonfinite) {
    out.clear();
    out_nonfinite = false;
    if (!logits || vocab <= 0) return false;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            out_nonfinite = true;
            return false;
        }
    }
    out.reserve(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        out.push_back({i, logits[i], 0.0});
    }
    auto better = [](const RankedCand& a, const RankedCand& b) {
        return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
    };
    const int k = (cfg.top_k > 0 && cfg.top_k < vocab) ? cfg.top_k : vocab;
    if (k < vocab) {
        std::partial_sort(out.begin(), out.begin() + k, out.end(), better);
        out.resize(static_cast<size_t>(k));
    } else {
        std::sort(out.begin(), out.end(), better);
    }

    const double max_l = static_cast<double>(out[0].logit);
    const double inv_t = 1.0 / std::max(static_cast<double>(kGreedyTempEps),
                                        static_cast<double>(cfg.temperature));
    double sum = 0.0;
    for (auto& c : out) {
        const double z = (static_cast<double>(c.logit) - max_l) * inv_t;
        const double w = std::exp(z);
        c.weight = (std::isfinite(w) && w > 0.0) ? w : 0.0;
        sum += c.weight;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        out.resize(1);
        out[0].weight = 1.0;
        return true;
    }
    const double p0 = out[0].weight / sum;
    size_t keep = out.size();
    if (cfg.min_p > 0.0f) {
        const double thresh = static_cast<double>(cfg.min_p) * p0;
        keep = 1;
        while (keep < out.size() && (out[keep].weight / sum) >= thresh) ++keep;
        out.resize(keep);
    }
    if (cfg.top_p < 1.0f && out.size() > 1) {
        double surviving = 0.0;
        for (const auto& c : out) surviving += c.weight;
        const double cut = static_cast<double>(cfg.top_p) * surviving;
        double cum = 0.0;
        size_t keep_p = 0;
        for (; keep_p < out.size(); ++keep_p) {
            cum += out[keep_p].weight;
            if (cum >= cut) { ++keep_p; break; }
        }
        out.resize(std::max<size_t>(1, keep_p));
    }
    double norm = 0.0;
    for (const auto& c : out) norm += c.weight;
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        out.resize(1);
        out[0].weight = 1.0;
        return true;
    }
    for (auto& c : out) c.weight /= norm;
    return true;
}

}  // namespace detail

// Deterministic host sampler for both greedy and stochastic sampling.
// Returns -1 and sets *out_nonfinite = true when any logit is NaN/+Inf/-Inf.
inline int32_t sample_row_deterministic(const float* logits, int vocab,
                                        const SamplingConfig& cfg,
                                        std::mt19937_64& rng,
                                        bool* out_nonfinite = nullptr) {
    if (out_nonfinite) *out_nonfinite = false;
    if (!logits || vocab <= 0) return -1;
    if (cfg.is_greedy()) {
        const GreedyRow g = reduce_greedy_row(logits, vocab);
        if (g.nonfinite || g.id < 0) {
            if (out_nonfinite) *out_nonfinite = (g.nonfinite != 0);
            return -1;
        }
        return g.id;
    }
    std::vector<detail::RankedCand> cands;
    bool nf = false;
    if (!detail::build_target_support(logits, vocab, cfg, cands, nf) || cands.empty()) {
        if (out_nonfinite) *out_nonfinite = nf;
        return -1;
    }
    double total = 0.0;
    for (const auto& c : cands) total += c.weight;
    std::uniform_real_distribution<double> u(0.0, total);
    const double r = u(rng);
    double acc = 0.0;
    int32_t last_pos = cands.front().id;
    for (const auto& c : cands) {
        if (c.weight > 0.0) {
            last_pos = c.id;
            acc += c.weight;
            if (acc > r) return c.id;
        }
    }
    return last_pos;
}

// Deterministic Exact-ZE exponential-race sampler keyed by (seed, abs_pos, token_id).
inline int32_t sample_row_ze(const float* logits, int vocab,
                             const SamplingConfig& cfg,
                             uint64_t seed, uint64_t abs_pos,
                             bool* out_nonfinite = nullptr) {
    if (out_nonfinite) *out_nonfinite = false;
    if (!logits || vocab <= 0) return -1;
    if (cfg.is_greedy()) {
        const GreedyRow g = reduce_greedy_row(logits, vocab);
        if (g.nonfinite || g.id < 0) {
            if (out_nonfinite) *out_nonfinite = (g.nonfinite != 0);
            return -1;
        }
        return g.id;
    }
    std::vector<detail::RankedCand> cands;
    bool nf = false;
    if (!detail::build_target_support(logits, vocab, cfg, cands, nf) || cands.empty()) {
        if (out_nonfinite) *out_nonfinite = nf;
        return -1;
    }
    bool have_best = false;
    double best_sc = -std::numeric_limits<double>::infinity();
    int32_t best_id = cands.front().id;
    for (const auto& c : cands) {
        if (c.weight <= 0.0) continue;
        const double u = ze_exp_race_u(seed, abs_pos, static_cast<uint32_t>(c.id));
        const double sc = std::log(u) / c.weight;
        if (!have_best || sc > best_sc || (sc == best_sc && c.id < best_id)) {
            have_best = true;
            best_sc = sc;
            best_id = c.id;
        }
    }
    return best_id;
}

// Exact Leviathan speculative verification for one row against draft proposal distribution q.
// Uses strict acceptance (p_x > 0 && u * q_x < p_x) and ascending token-ID residual CDF scan.
inline int32_t verify_row_leviathan(const float* logits, int vocab,
                                    const SamplingConfig& cfg,
                                    int32_t draft_tok,
                                    const std::vector<DraftCand>* draft_cands,
                                    std::mt19937_64& rng,
                                    bool* out_accepted = nullptr,
                                    bool* out_nonfinite = nullptr) {
    if (out_accepted) *out_accepted = false;
    if (out_nonfinite) *out_nonfinite = false;
    if (!logits || vocab <= 0) return -1;
    if (cfg.is_greedy()) {
        const GreedyRow g = reduce_greedy_row(logits, vocab);
        if (g.nonfinite || g.id < 0) {
            if (out_nonfinite) *out_nonfinite = (g.nonfinite != 0);
            return -1;
        }
        if (out_accepted && draft_tok >= 0 && g.id == draft_tok) *out_accepted = true;
        return g.id;
    }
    std::vector<detail::RankedCand> cands;
    bool nf = false;
    if (!detail::build_target_support(logits, vocab, cfg, cands, nf) || cands.empty()) {
        if (out_nonfinite) *out_nonfinite = nf;
        return -1;
    }
    auto lookup_q = [&](int32_t id) -> double {
        if (!draft_cands) return 0.0;
        for (const auto& dc : *draft_cands) {
            if (dc.id == id && dc.q > 0.0f && std::isfinite(dc.q)) return static_cast<double>(dc.q);
        }
        return 0.0;
    };

    const bool has_draft = (draft_tok >= 0 && draft_cands != nullptr);
    if (has_draft) {
        double p_x = 0.0;
        for (const auto& c : cands) {
            if (c.id == draft_tok) { p_x = c.weight; break; }
        }
        const double q_x = lookup_q(draft_tok);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double u_acc = u01(rng);
        if (p_x > 0.0 && q_x > 0.0 && (u_acc * q_x < p_x)) {
            if (out_accepted) *out_accepted = true;
            return draft_tok;
        }
        if (p_x > 0.0 && q_x <= 0.0) {
            // Draft assigned zero probability to a positive-mass target token; accept immediately.
            if (out_accepted) *out_accepted = true;
            return draft_tok;
        }
    }

    // Residual CDF scan strictly in ascending token-ID order.
    std::sort(cands.begin(), cands.end(), [](const detail::RankedCand& a, const detail::RankedCand& b) {
        return a.id < b.id;
    });
    double res_sum = 0.0;
    std::vector<double> residual(cands.size(), 0.0);
    for (size_t i = 0; i < cands.size(); ++i) {
        const double q_i = has_draft ? lookup_q(cands[i].id) : 0.0;
        const double r_i = std::max(0.0, cands[i].weight - q_i);
        residual[i] = r_i;
        res_sum += r_i;
    }
    if (res_sum <= 0.0) {
        // Fallback to target distribution if numerical drift collapsed residual mass.
        for (size_t i = 0; i < cands.size(); ++i) {
            residual[i] = cands[i].weight;
            res_sum += cands[i].weight;
        }
    }
    std::uniform_real_distribution<double> ures(0.0, res_sum);
    const double r = ures(rng);
    double acc = 0.0;
    int32_t last_pos = cands.front().id;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (residual[i] > 0.0) {
            last_pos = cands[i].id;
            acc += residual[i];
            if (acc > r) return cands[i].id;
        }
    }
    return last_pos;
}

// Simple prefix verify result compatible with HIP muse_sampling.hpp::VerifiedPrefix.
struct VerifiedPrefix {
    int keep = 1;
    int32_t pending = -1;
    bool saw_nonfinite = false;
};

// Host prefix verification compatible with HIP verify_prefix.
// ids[0] is the already-emitted anchor; scores[j * vocab .. (j+1) * vocab) predicts ids[j+1].
// Never consumes RNG past a miss, nonfinite row, or stop token.
inline VerifiedPrefix verify_prefix_simple(const std::vector<int32_t>& ids, const float* scores,
                                           int vocab, const SamplingConfig& cfg,
                                           const std::vector<int32_t>& history,
                                           std::mt19937_64& rng,
                                           int32_t eos = -1, int32_t eot = -1) {
    VerifiedPrefix out;
    if (!scores || vocab <= 0 || ids.size() <= 1) return out;
    SlidingPenaltyWindow pen;
    pen.reset(cfg, vocab);
    if (cfg.penalties_active()) {
        const size_t from = (cfg.penalty_last_n < 0 || static_cast<size_t>(cfg.penalty_last_n) >= history.size())
            ? 0
            : history.size() - static_cast<size_t>(cfg.penalty_last_n);
        for (size_t i = from; i < history.size(); ++i) pen.push_token(history[i]);
    }
    std::vector<float> row;
    for (size_t i = 1; i < ids.size(); ++i) {
        const float* src = scores + (i - 1) * static_cast<size_t>(vocab);
        if (!std::all_of(src, src + vocab, [](float x) { return std::isfinite(x); })) {
            out.saw_nonfinite = true;
            break;
        }
        row.assign(src, src + vocab);
        if (pen.active()) pen.apply_to_row(row.data(), vocab);
        bool nf = false;
        const int32_t tok = sample_row_deterministic(row.data(), vocab, cfg, rng, &nf);
        if (nf || tok < 0) {
            out.saw_nonfinite = true;
            break;
        }
        if (tok != ids[i]) {
            out.pending = tok;
            break;
        }
        ++out.keep;
        if ((eos >= 0 && tok == eos) || (eot >= 0 && tok == eot)) break;
        if (pen.active()) pen.push_token(tok);
    }
    return out;
}

struct VerifyResult {
    int accepted = 0;
    int path_len = 1;
    int32_t bonus_token = -1;
    std::vector<int32_t> path;
    std::vector<int32_t> committed_tokens;
    std::vector<int32_t> verified_ids;
    bool saw_nonfinite = false;
};

// Unified verification across chain and tree topologies for Greedy, ExactZe, and Leviathan.
inline VerifyResult verify_tree_or_chain(const DraftTree& tree,
                                         const float* logits,
                                         int vocab,
                                         const SamplingConfig& cfg,
                                         VerifyMode mode,
                                         const SlidingPenaltyWindow* pen_window,
                                         uint64_t abs_pos0,
                                         const std::vector<std::vector<DraftCand>>* draft_cands,
                                         std::mt19937_64& rng) {
    VerifyResult vr;
    if (!tree.is_valid() || !logits || vocab <= 0) {
        vr.saw_nonfinite = true;
        return vr;
    }
    const int n = tree.n_nodes;
    vr.verified_ids.assign(static_cast<size_t>(n), -1);
    std::vector<uint8_t> nonfinite(static_cast<size_t>(n), 0);
    std::vector<float> row_buf;
    const bool apply_pen = (pen_window != nullptr && pen_window->active());
    const uint64_t seed = cfg.effective_seed();

    if (mode == VerifyMode::Leviathan && tree.is_chain) {
        vr.path.push_back(0);
        int u = 0;
        while (u < n) {
            const float* src = logits + static_cast<size_t>(u) * static_cast<size_t>(vocab);
            const float* row = src;
            if (apply_pen) {
                row_buf.assign(src, src + vocab);
                pen_window->apply_speculative_row(u, tree.token_ids.data(), n, row_buf.data(), vocab);
                row = row_buf.data();
            }
            const bool has_next = (u + 1 < n);
            const int32_t draft_tok = has_next ? tree.token_ids[static_cast<size_t>(u + 1)] : -1;
            const std::vector<DraftCand>* cands =
                (has_next && draft_cands && static_cast<size_t>(u) < draft_cands->size())
                    ? &(*draft_cands)[static_cast<size_t>(u)]
                    : nullptr;
            bool acc = false;
            bool nf = false;
            const int32_t tok = verify_row_leviathan(row, vocab, cfg, draft_tok, cands, rng, &acc, &nf);
            if (nf || tok < 0) {
                nonfinite[static_cast<size_t>(u)] = 1;
                vr.saw_nonfinite = true;
                vr.bonus_token = -1;
                break;
            }
            vr.verified_ids[static_cast<size_t>(u)] = tok;
            if (!has_next) {
                vr.bonus_token = tok;
                break;
            }
            if (!acc) {
                vr.bonus_token = tok;
                break;
            }
            vr.path.push_back(u + 1);
            ++u;
        }
        vr.path_len = static_cast<int>(vr.path.size());
        vr.accepted = vr.path_len - 1;
        vr.committed_tokens.reserve(static_cast<size_t>(vr.path_len));
        for (int i = 1; i < vr.path_len; ++i) {
            vr.committed_tokens.push_back(tree.token_ids[static_cast<size_t>(vr.path[i])]);
        }
        if (!vr.saw_nonfinite && vr.bonus_token >= 0) {
            vr.committed_tokens.push_back(vr.bonus_token);
        }
        return vr;
    }

    for (int u = 0; u < n; ++u) {
        const float* src = logits + static_cast<size_t>(u) * static_cast<size_t>(vocab);
        const float* row = src;
        if (apply_pen) {
            row_buf.assign(src, src + vocab);
            pen_window->apply_speculative_row(u, tree.token_ids.data(), n, row_buf.data(), vocab);
            row = row_buf.data();
        }
        bool nf = false;
        int32_t tok = -1;
        if (mode == VerifyMode::Greedy || cfg.is_greedy()) {
            const GreedyRow g = reduce_greedy_row(row, vocab);
            nf = (g.nonfinite != 0);
            tok = nf ? -1 : g.id;
        } else if (mode == VerifyMode::ExactZe) {
            const uint64_t abs_pos = abs_pos0 + static_cast<uint64_t>(tree.depth[static_cast<size_t>(u)]);
            tok = sample_row_ze(row, vocab, cfg, seed, abs_pos, &nf);
        } else {
            tok = sample_row_deterministic(row, vocab, cfg, rng, &nf);
        }
        nonfinite[static_cast<size_t>(u)] = nf ? 1 : 0;
        vr.verified_ids[static_cast<size_t>(u)] = tok;
    }

    const TreeWalkResult tw = walk_tree(tree, vr.verified_ids.data(), nonfinite.data());
    vr.accepted = tw.accepted;
    vr.path_len = tw.path_len;
    vr.bonus_token = tw.bonus_token;
    vr.path = tw.path;
    vr.committed_tokens = tw.committed_tokens;
    vr.saw_nonfinite = tw.saw_nonfinite;
    return vr;
}

// Narrow backend execution port implemented by CUDA, HIP, and CPU fake adapters.
struct ExecutionPort {
    virtual ~ExecutionPort() = default;

    virtual int vocab_size() const = 0;
    virtual int max_verify_rows() const = 0;
    virtual int max_context() const = 0;
    virtual int eos_id() const = 0;
    virtual int eot_id() const = 0;

    virtual void propose_draft(int32_t anchor_tok, int pos, int max_nodes,
                               std::vector<int32_t>& out_draft_ids,
                               std::vector<std::vector<DraftCand>>& out_alt_cands) = 0;

    virtual void forward_verify(const DraftTree& tree, int pos,
                                std::vector<float>& out_logits) = 0;

    virtual void compact_tree_state(int pos, const std::vector<int32_t>& path) = 0;

    virtual void commit_step(int pos, int commit_count) = 0;

    virtual void forward_single(int32_t tok, int pos,
                                std::vector<float>& out_logits) = 0;
};

struct ControllerConfig {
    int max_verify_rows = 16;  // parameterized width (supports 1, 4, 8, 16, 32, ...)
    bool enable_tree = false;
    int tree_branch_levels = 2;
    VerifyMode verify_mode = VerifyMode::Greedy;
    bool stop_on_nonfinite = true;
    SamplingConfig sampling{};
};

struct ControllerStats {
    int generated_tokens = 0;
    int rounds = 0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    int tree_rounds = 0;
    int plain_rounds = 0;
    int nonfinite_stops = 0;
    bool hit_stop_token = false;
    bool cancelled = false;
};

class SpeculativeController {
public:
    SpeculativeController(ExecutionPort& port, ControllerConfig cfg)
        : port_(port), cfg_(std::move(cfg)) {
        if (cfg_.max_verify_rows < 1) {
            throw std::invalid_argument("max_verify_rows must be >= 1");
        }
    }

    const ControllerConfig& config() const noexcept { return cfg_; }

    // Run a full multi-round speculative decode loop starting from initial_tok at position pos0.
    // Returns the final logical KV position after all committed tokens.
    int run_generation(const std::vector<int32_t>& prompt_ids,
                       int pos0,
                       int32_t initial_tok,
                       int max_tokens,
                       std::vector<int32_t>& out_generated,
                       ControllerStats& out_stats,
                       const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                       const std::vector<int32_t>* penalty_prompt_override = nullptr) {
        out_generated.clear();
        out_stats = {};
        if (max_tokens < 1) return pos0;

        const int vocab = port_.vocab_size();
        const int max_ctx = port_.max_context();
        const int eos = port_.eos_id();
        const int eot = port_.eot_id();
        const int port_m = port_.max_verify_rows();
        const int max_m = std::max(1, std::min(cfg_.max_verify_rows, port_m));

        auto is_stop = [&](int32_t tok) -> bool {
            return !cfg_.sampling.ignore_eos && ((eos >= 0 && tok == eos) || (eot >= 0 && tok == eot));
        };

        SlidingPenaltyWindow pen;
        pen.init_from_prompt(prompt_ids, cfg_.sampling, vocab, penalty_prompt_override);
        if (pen.active()) pen.push_token(initial_tok);

        std::mt19937_64 rng(cfg_.sampling.effective_seed());
        out_generated.reserve(static_cast<size_t>(max_tokens));
        out_generated.push_back(initial_tok);
        out_stats.generated_tokens = 1;
        out_stats.rounds = 1;

        if (on_delta && !on_delta({initial_tok})) {
            out_stats.cancelled = true;
            return pos0;
        }
        if (is_stop(initial_tok)) {
            out_stats.hit_stop_token = true;
            return pos0;
        }

        int pos = pos0;
        int32_t tok = initial_tok;
        std::vector<int32_t> draft_ids;
        std::vector<std::vector<DraftCand>> alt_cands;
        std::vector<float> logits;

        while (static_cast<int>(out_generated.size()) < max_tokens && pos < max_ctx) {
            const int ctx_room = max_ctx - pos;
            const int remaining = max_tokens - static_cast<int>(out_generated.size());
            const int width = std::min({max_m, ctx_room, remaining});

            if (width >= 2) {
                port_.propose_draft(tok, pos, width, draft_ids, alt_cands);
                if (draft_ids.empty()) {
                    draft_ids.assign(1, tok);
                } else {
                    draft_ids[0] = tok;
                }
                const int eff_width = std::min(width, static_cast<int>(draft_ids.size()));
                const bool tree_eligible = cfg_.enable_tree &&
                                           !pen.active() &&
                                           eff_width >= 3 &&
                                           (cfg_.verify_mode == VerifyMode::Greedy ||
                                            cfg_.verify_mode == VerifyMode::ExactZe ||
                                            cfg_.sampling.is_greedy());
                DraftTree tree;
                if (tree_eligible) {
                    tree = DraftTree::make_branching_tree(
                        draft_ids, alt_cands, vocab, cfg_.tree_branch_levels, eff_width);
                    ++out_stats.tree_rounds;
                } else {
                    tree = DraftTree::make_chain(draft_ids.data(), eff_width);
                }

                port_.forward_verify(tree, pos, logits);
                const VerifyResult vr = verify_tree_or_chain(
                    tree, logits.data(), vocab, cfg_.sampling, cfg_.verify_mode,
                    pen.active() ? &pen : nullptr,
                    static_cast<uint64_t>(pos),
                    (cfg_.verify_mode == VerifyMode::Leviathan) ? &alt_cands : nullptr,
                    rng);

                if (vr.saw_nonfinite) {
                    ++out_stats.nonfinite_stops;
                    // Commit only the verified prefix before the nonfinite row.
                    if (tree.n_nodes > 1 && vr.path_len > 1 && !tree.is_chain) {
                        port_.compact_tree_state(pos, vr.path);
                    }
                    const int emit_n = std::min(vr.accepted, remaining);
                    std::vector<int32_t> step_tokens;
                    for (int i = 0; i < emit_n; ++i) {
                        const int32_t t = tree.token_ids[static_cast<size_t>(vr.path[static_cast<size_t>(i + 1)])];
                        out_generated.push_back(t);
                        step_tokens.push_back(t);
                        if (pen.active()) pen.push_token(t);
                        tok = t;
                        if (is_stop(t)) { out_stats.hit_stop_token = true; break; }
                    }
                    if (emit_n > 0) {
                        port_.commit_step(pos, emit_n);
                        pos += emit_n;
                    }
                    out_stats.drafts_offered += std::min(eff_width - 1, std::max(0, remaining - 1));
                    out_stats.drafts_accepted += emit_n;
                    ++out_stats.rounds;
                    if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) {
                        out_stats.cancelled = true;
                    }
                    if (cfg_.stop_on_nonfinite) break;
                    continue;
                }

                if (!tree.is_chain && vr.path_len > 1) {
                    port_.compact_tree_state(pos, vr.path);
                }
                const int commit_n = vr.path_len;
                port_.commit_step(pos, commit_n);
                pos += commit_n;

                const int offer_cap = std::min(eff_width - 1, std::max(0, remaining - 1));
                int retained_acc = 0;
                std::vector<int32_t> step_tokens;
                bool hit_eos = false;
                for (int i = 0; i < static_cast<int>(vr.committed_tokens.size()); ++i) {
                    const int32_t t = vr.committed_tokens[static_cast<size_t>(i)];
                    if (static_cast<int>(out_generated.size()) < max_tokens) {
                        out_generated.push_back(t);
                        step_tokens.push_back(t);
                        if (i < vr.accepted) ++retained_acc;
                        if (pen.active()) pen.push_token(t);
                    }
                    tok = t;
                    if (is_stop(t)) {
                        hit_eos = true;
                        out_stats.hit_stop_token = true;
                        break;
                    }
                }
                out_stats.drafts_offered += offer_cap;
                out_stats.drafts_accepted += retained_acc;
                ++out_stats.rounds;
                if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) {
                    out_stats.cancelled = true;
                    break;
                }
                if (hit_eos) break;
            } else {
                // Single-token target decode (M == 1 or tail near max_ctx).
                port_.forward_single(tok, pos, logits);
                ++pos;
                ++out_stats.plain_rounds;
                if (pen.active()) pen.apply_to_row(logits.data(), vocab);
                bool nf = false;
                int32_t next_tok = -1;
                if (cfg_.verify_mode == VerifyMode::ExactZe && !cfg_.sampling.is_greedy()) {
                    next_tok = sample_row_ze(logits.data(), vocab, cfg_.sampling,
                                             cfg_.sampling.effective_seed(),
                                             static_cast<uint64_t>(pos - 1), &nf);
                } else {
                    next_tok = sample_row_deterministic(logits.data(), vocab, cfg_.sampling, rng, &nf);
                }
                if (nf || next_tok < 0) {
                    ++out_stats.nonfinite_stops;
                    ++out_stats.rounds;
                    if (cfg_.stop_on_nonfinite) break;
                    continue;
                }
                tok = next_tok;
                out_generated.push_back(tok);
                if (pen.active()) pen.push_token(tok);
                ++out_stats.rounds;
                if (on_delta && !on_delta({tok})) {
                    out_stats.cancelled = true;
                    break;
                }
                if (is_stop(tok)) {
                    out_stats.hit_stop_token = true;
                    break;
                }
            }
        }

        out_stats.generated_tokens = static_cast<int>(out_generated.size());
        return pos;
    }

private:
    ExecutionPort& port_;
    ControllerConfig cfg_;
};

// In-memory CPU fake adapter implementing ExecutionPort for deterministic tests.
class CpuFakeAdapter final : public ExecutionPort {
public:
    using LogitFn = std::function<void(int abs_pos, int32_t prev_tok, float* out_row, int vocab)>;
    using DraftFn = std::function<void(int32_t anchor, int pos, int max_nodes,
                                       std::vector<int32_t>& draft_ids,
                                       std::vector<std::vector<DraftCand>>& alt_cands)>;

    CpuFakeAdapter(int vocab, int max_verify_rows, int max_context,
                   int eos_id, int eot_id,
                   LogitFn logit_fn, DraftFn draft_fn)
        : vocab_(vocab),
          max_verify_rows_(max_verify_rows),
          max_context_(max_context),
          eos_id_(eos_id),
          eot_id_(eot_id),
          logit_fn_(std::move(logit_fn)),
          draft_fn_(std::move(draft_fn)) {
        kv_tokens_.resize(static_cast<size_t>(max_context), -1);
    }

    int vocab_size() const override { return vocab_; }
    int max_verify_rows() const override { return max_verify_rows_; }
    int max_context() const override { return max_context_; }
    int eos_id() const override { return eos_id_; }
    int eot_id() const override { return eot_id_; }

    void propose_draft(int32_t anchor_tok, int pos, int max_nodes,
                       std::vector<int32_t>& out_draft_ids,
                       std::vector<std::vector<DraftCand>>& out_alt_cands) override {
        draft_fn_(anchor_tok, pos, max_nodes, out_draft_ids, out_alt_cands);
    }

    void forward_verify(const DraftTree& tree, int pos,
                        std::vector<float>& out_logits) override {
        out_logits.assign(static_cast<size_t>(tree.n_nodes) * static_cast<size_t>(vocab_), 0.0f);
        last_tree_pos_ = pos;
        last_tree_n_ = tree.n_nodes;
        for (int i = 0; i < tree.n_nodes; ++i) {
            kv_tokens_[static_cast<size_t>(pos + i)] = tree.token_ids[static_cast<size_t>(i)];
            const int abs_p = pos + tree.depth[static_cast<size_t>(i)];
            logit_fn_(abs_p, tree.token_ids[static_cast<size_t>(i)],
                      out_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(vocab_),
                      vocab_);
        }
        ++verify_calls;
    }

    void compact_tree_state(int pos, const std::vector<int32_t>& path) override {
        if (pos != last_tree_pos_ || path.empty()) {
            throw std::logic_error("compact_tree_state called out of order");
        }
        compact_rows_inplace(kv_tokens_.data() + static_cast<size_t>(pos), 1, path);
        ++compact_calls;
        last_compact_path = path;
    }

    void commit_step(int pos, int commit_count) override {
        committed_end = std::max(committed_end, pos + commit_count);
        ++commit_calls;
    }

    void forward_single(int32_t tok, int pos, std::vector<float>& out_logits) override {
        out_logits.assign(static_cast<size_t>(vocab_), 0.0f);
        kv_tokens_[static_cast<size_t>(pos)] = tok;
        logit_fn_(pos, tok, out_logits.data(), vocab_);
        committed_end = std::max(committed_end, pos + 1);
        ++single_calls;
    }

    int verify_calls = 0;
    int compact_calls = 0;
    int commit_calls = 0;
    int single_calls = 0;
    int committed_end = 0;
    std::vector<int32_t> last_compact_path;
    const std::vector<int32_t>& kv_tokens() const noexcept { return kv_tokens_; }

private:
    int vocab_ = 0;
    int max_verify_rows_ = 16;
    int max_context_ = 128;
    int eos_id_ = -1;
    int eot_id_ = -1;
    LogitFn logit_fn_;
    DraftFn draft_fn_;
    int last_tree_pos_ = -1;
    int last_tree_n_ = 0;
    std::vector<int32_t> kv_tokens_;
};

}  // namespace strata::glimmer::spec
