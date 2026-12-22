// Host-only unified KV prefix ledger owning target SWA ring watermarks,
// full-KV extents, draft KV ring validity, prefix checkpoints, cancellation
// rollback, solo-vs-batch slot overlap rules, and immutable CoW prefix sharing.
// Zero GPU header dependencies; reusable by CUDA, HIP, and CPU tests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glimmer_plan.hpp"

namespace strata::glimmer::kv {

using strata::glimmer::PlanCheck;
using strata::glimmer::validate_swa_resume;

// Exact multimodal prefix matching aligned with HIP muse_prefix.hpp::common.
// Token id -1 represents projected image embedding slots whose float rows
// must match element-for-element (NaN-rejecting via !(a == b)).
inline size_t common_prefix_multimodal(const std::vector<int32_t>& cached,
                                       const std::vector<int32_t>& ids,
                                       const std::vector<float>& previous_rows,
                                       const std::vector<float>& new_rows,
                                       size_t width) noexcept {
    if (width == 0 && (!previous_rows.empty() || !new_rows.empty())) return 0;
    size_t pos = 0;
    size_t offset = 0;
    while (pos < cached.size() && pos < ids.size() && cached[pos] == ids[pos]) {
        if (ids[pos] != -1) {
            ++pos;
            continue;
        }
        const size_t first = pos;
        while (pos < ids.size() && ids[pos] == -1) ++pos;
        size_t cached_end = first;
        while (cached_end < cached.size() && cached[cached_end] == -1) ++cached_end;
        const size_t run = pos - first;
        if (cached_end != pos || width == 0 ||
            run > std::numeric_limits<size_t>::max() / width) {
            return first;
        }
        const size_t count = run * width;
        if (count > previous_rows.size() || offset > previous_rows.size() - count ||
            count > new_rows.size() || offset > new_rows.size() - count) {
            return first;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!(previous_rows[offset + i] == new_rows[offset + i])) return first;
        }
        offset += count;
    }
    return pos;
}

inline size_t common_prefix_tokens(const std::vector<int32_t>& cached,
                                   const std::vector<int32_t>& ids,
                                   size_t max_len = std::numeric_limits<size_t>::max()) noexcept {
    const size_t lim = std::min({cached.size(), ids.size(), max_len});
    size_t pos = 0;
    while (pos < lim && cached[pos] == ids[pos]) ++pos;
    return pos;
}

inline size_t skipped_embeddings(const std::vector<int32_t>& ids,
                                 size_t reuse, size_t width) noexcept {
    const size_t n = std::min(reuse, ids.size());
    return static_cast<size_t>(std::count(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n), -1)) * width;
}

inline constexpr bool swa_pos_available(int64_t pos, int64_t oldest, int64_t window) noexcept {
    if (pos < 0 || oldest < 0 || window < 0) return false;
    return oldest == 0 || (pos + 1 - window >= oldest);
}

struct KvLedgerConfig {
    int64_t max_context = 4096;
    int max_batch = 1;
    int64_t slot_global_cap = 4096;
    int64_t target_swa_ring_cap = 2048;  // 0 disables ring wrap tracking
    int64_t target_sw_win = 2048;        // 0 means full attention
    int64_t draft_kv_ring_cap = 0;       // 0 disables draft ring tracking
    int64_t draft_sw_win = 0;
    int64_t draft_block_size = 16;
    bool draft_enabled = false;

    constexpr bool valid() const noexcept {
        return max_context >= 1 &&
               max_batch >= 1 &&
               slot_global_cap >= 1 &&
               target_swa_ring_cap >= 0 &&
               target_sw_win >= 0 &&
               draft_kv_ring_cap >= 0 &&
               draft_sw_win >= 0 &&
               draft_block_size >= 1;
    }
};

// Draft KV ring high-water tracker aligned with HIP muse_sampling.hpp::DraftSpan
// and CUDA draft_kv_oldest / draft_kv_valid_from / draft_kv_dirty.
struct DraftRingState {
    int64_t end = 0;
    int64_t written = 0;
    int64_t oldest = 0;
    int64_t valid_from = 0;
    bool dirty = false;

    void reset() noexcept {
        end = 0;
        written = 0;
        oldest = 0;
        valid_from = 0;
        dirty = false;
    }

    void record_write(int64_t exclusive_end, int64_t ring_cap) noexcept {
        if (exclusive_end > written) written = exclusive_end;
        if (ring_cap > 0) {
            const int64_t ev = written - ring_cap;
            oldest = ev > 0 ? ev : 0;
        }
    }

    void note_skipped_taps(int64_t exclusive_end) noexcept {
        if (exclusive_end > valid_from) valid_from = exclusive_end;
    }

    int64_t required_oldest(int64_t target_oldest, int64_t first_query,
                            int64_t window, int64_t ring_cap) const noexcept {
        const int64_t ring_oldest = (ring_cap > 0 && written > ring_cap) ? (written - ring_cap) : 0;
        const int64_t earliest = (window > 0 && first_query + 1 - window > 0)
            ? (first_query + 1 - window)
            : 0;
        return earliest < ring_oldest ? std::max(target_oldest, ring_oldest) : target_oldest;
    }

    int64_t floor() const noexcept {
        return std::max(oldest, valid_from);
    }

    int64_t rewind_prefix(int64_t prefix, int64_t first_query,
                          int64_t window, int64_t ring_cap) noexcept {
        const int64_t ring_oldest = (ring_cap > 0 && written > ring_cap) ? (written - ring_cap) : 0;
        const int64_t earliest = (window > 0 && first_query + 1 - window > 0)
            ? (first_query + 1 - window)
            : 0;
        if (dirty || prefix <= 0 || prefix > end ||
            (first_query >= 0 && prefix > first_query) ||
            earliest < ring_oldest || earliest < valid_from) {
            reset();
            return 0;
        }
        end = prefix;
        return prefix;
    }
};

// Prefix checkpoints aligned with HIP muse_prefix.hpp::Checkpoints.
// Maintains one pre-wrap snapshot (able to restore short prefixes) and one
// recent prompt-end snapshot.
class PrefixCheckpoints {
public:
    struct Snapshot {
        size_t end = 0;
        int64_t target_swa_oldest = 0;
        int64_t draft_oldest = 0;
        int64_t draft_valid_from = 0;
        std::vector<uint8_t> data;
    };

    template <typename Transfer>
    bool capture(size_t pos, int64_t target_oldest, int64_t ring_cap, int64_t chunk,
                 bool prompt_end, size_t bytes,
                 int64_t draft_oldest, int64_t draft_valid_from,
                 Transfer&& transfer) {
        if (disabled_ || bytes == 0 || pos == 0) return false;
        Snapshot* slot = nullptr;
        if (target_oldest == 0 && ring_cap > 0 &&
            static_cast<int64_t>(pos) + chunk > ring_cap) {
            slot = &first_;
        } else if (prompt_end) {
            slot = &recent_;
        }
        if (!slot || slot->end == pos) return false;
        try {
            slot->data.resize(bytes);
        } catch (const std::bad_alloc&) {
            disabled_ = true;
            return false;
        }
        transfer(slot->data.data(), true);
        slot->end = pos;
        slot->target_swa_oldest = target_oldest;
        slot->draft_oldest = draft_oldest;
        slot->draft_valid_from = draft_valid_from;
        return true;
    }

    template <typename Transfer>
    size_t restore(size_t match, int64_t& target_oldest, int64_t window,
                   int64_t* out_draft_oldest, int64_t* out_draft_valid_from,
                   Transfer&& transfer) {
        if (swa_pos_available(static_cast<int64_t>(match), target_oldest, window)) {
            return match;
        }
        const Snapshot* best = nullptr;
        size_t resume = 0;
        for (const Snapshot* slot : {&first_, &recent_}) {
            if (slot->end == 0) continue;
            const size_t pos = std::min(match, slot->end);
            if (pos > resume &&
                swa_pos_available(static_cast<int64_t>(pos), slot->target_swa_oldest, window)) {
                resume = pos;
                best = slot;
            }
        }
        if (best) {
            transfer(const_cast<uint8_t*>(best->data.data()), false);
            target_oldest = best->target_swa_oldest;
            if (out_draft_oldest) *out_draft_oldest = best->draft_oldest;
            if (out_draft_valid_from) *out_draft_valid_from = best->draft_valid_from;
        }
        return resume;
    }

    void truncate(size_t reuse) noexcept {
        if (first_.end > reuse) first_.end = 0;
        if (recent_.end > reuse) recent_.end = 0;
    }

    void clear() noexcept {
        first_.end = 0;
        first_.target_swa_oldest = 0;
        first_.draft_oldest = 0;
        first_.draft_valid_from = 0;
        recent_.end = 0;
        recent_.target_swa_oldest = 0;
        recent_.draft_oldest = 0;
        recent_.draft_valid_from = 0;
    }

    bool disabled() const noexcept { return disabled_; }
    size_t first_end() const noexcept { return first_.end; }
    size_t recent_end() const noexcept { return recent_.end; }

private:
    Snapshot first_{};
    Snapshot recent_{};
    bool disabled_ = false;
};

struct ResumePlan {
    int64_t start_pos = 0;
    int64_t cached_tokens = 0;
    int64_t fresh_tokens = 0;
    bool reused_prefix = false;
    bool needs_full_rebuild = false;
    bool cleared_draft_ring = false;
    bool rejected = false;
    const char* reason = "";
};

struct WriteTicket {
    bool active = false;
    bool is_solo = true;
    int slot = 0;
    int64_t pos0 = 0;
    int64_t planned_end = 0;
    int64_t inv_end_pos = 0;
    bool uses_draft = false;
    uint64_t epoch = 0;
};

struct ImmutablePrefixBlock {
    uint64_t id = 0;
    uint64_t refcount = 0;
    bool immutable = true;
    std::vector<int32_t> tokens;
    int64_t target_swa_oldest = 0;
};

struct SlotLedgerState {
    std::vector<int32_t> cached_prompt;
    int64_t pos = 0;
    int64_t target_swa_oldest = 0;
    bool kv_corrupted = false;
    PrefixCheckpoints checkpoints{};
    uint64_t shared_prefix_id = 0;
    size_t shared_prefix_len = 0;
};

class KvPrefixLedger {
public:
    explicit KvPrefixLedger(KvLedgerConfig cfg = {}) : cfg_(cfg) {
        if (!cfg_.valid()) {
            throw std::invalid_argument("Invalid KvLedgerConfig");
        }
        slots_.resize(static_cast<size_t>(cfg_.max_batch));
        active_epoch_.assign(static_cast<size_t>(cfg_.max_batch), 0);
    }

    const KvLedgerConfig& config() const noexcept { return cfg_; }
    int64_t capacity() const noexcept { return cfg_.max_context; }
    int64_t kv_valid_end() const noexcept { return kv_valid_end_; }
    int64_t target_swa_oldest() const noexcept { return target_swa_oldest_; }
    bool kv_corrupted() const noexcept { return kv_corrupted_; }
    const DraftRingState& draft_ring() const noexcept { return draft_; }
    const std::vector<int32_t>& solo_cached_prompt() const noexcept { return solo_cached_prompt_; }
    int max_batch() const noexcept { return cfg_.max_batch; }

    const SlotLedgerState& slot_state(int slot) const {
        check_slot_index(slot);
        return slots_[static_cast<size_t>(slot)];
    }

    size_t active_shared_blocks() const noexcept { return shared_blocks_.size(); }

    uint64_t shared_prefix_refcount(uint64_t block_id) const noexcept {
        auto it = shared_blocks_.find(block_id);
        return it == shared_blocks_.end() ? 0 : it->second.refcount;
    }

    uint64_t slot_shared_prefix(int slot) const {
        check_slot_index(slot);
        return slots_[static_cast<size_t>(slot)].shared_prefix_id;
    }

    // Returns true if a solo write spanning [0, inv_end_pos) physically overlaps batch slot s.
    bool solo_overlaps_slot(int64_t inv_end_pos, int slot) const noexcept {
        if (slot <= 0 || slot >= cfg_.max_batch) return false;
        return inv_end_pos > static_cast<int64_t>(slot) * cfg_.slot_global_cap;
    }

    // Plan prefix reuse / resume for solo or batch slot operations without mutating state.
    ResumePlan plan_resume(int slot,
                           const std::vector<int32_t>& prompt_ids,
                           int64_t max_tokens,
                           bool reuse_prefix,
                           int64_t pos0_override = -1,
                           bool use_draft = false,
                           bool is_solo = true) const {
        ResumePlan plan;
        if (prompt_ids.empty() || max_tokens < 0) {
            plan.rejected = true;
            plan.reason = "prompt_ids must be non-empty and max_tokens >= 0";
            return plan;
        }
        if (!is_solo && (slot < 0 || slot >= cfg_.max_batch)) {
            plan.rejected = true;
            plan.reason = "invalid batch slot";
            return plan;
        }
        const int64_t n_prompt = static_cast<int64_t>(prompt_ids.size());
        const int64_t start_pos = pos0_override >= 0 ? pos0_override : 0;
        const int64_t cap = is_solo ? cfg_.max_context : cfg_.slot_global_cap;
        if (start_pos + n_prompt + max_tokens > cap) {
            plan.rejected = true;
            plan.reason = "Prompt + max_tokens exceeds capacity";
            return plan;
        }
        const bool corrupted = is_solo ? kv_corrupted_ : slots_[static_cast<size_t>(slot)].kv_corrupted;
        const int64_t valid_end = is_solo ? kv_valid_end_ : slots_[static_cast<size_t>(slot)].pos;
        const int64_t swa_oldest = is_solo ? target_swa_oldest_ : slots_[static_cast<size_t>(slot)].target_swa_oldest;

        if (pos0_override > 0) {
            const PlanCheck chk = validate_swa_resume(
                static_cast<int>(cfg_.target_swa_ring_cap),
                static_cast<int>(cfg_.target_sw_win),
                swa_oldest,
                static_cast<int>(pos0_override),
                static_cast<int>(valid_end),
                corrupted);
            if (!chk) {
                plan.rejected = true;
                plan.reason = chk.reason;
                return plan;
            }
            plan.start_pos = pos0_override;
            plan.fresh_tokens = n_prompt;
            plan.needs_full_rebuild = false;
            return plan;
        }

        const std::vector<int32_t>& cached_vec =
            is_solo ? solo_cached_prompt_ : slots_[static_cast<size_t>(slot)].cached_prompt;
        int64_t cached = 0;
        const bool draft_blocked = is_solo && use_draft && cfg_.draft_enabled && draft_.dirty;
        if (!corrupted && !draft_blocked && reuse_prefix && pos0_override < 0 && !cached_vec.empty()) {
            const size_t max_match = n_prompt > 1 ? static_cast<size_t>(n_prompt - 1) : 0;
            cached = static_cast<int64_t>(common_prefix_tokens(cached_vec, prompt_ids, max_match));
            if (cached > 0 && cfg_.target_swa_ring_cap > 0 && swa_oldest > 0) {
                if (!swa_pos_available(cached, swa_oldest, cfg_.target_sw_win)) {
                    cached = 0;
                }
            }
            if (cached > 0 && is_solo && use_draft && cfg_.draft_enabled) {
                const int64_t earliest_df = (cfg_.draft_sw_win > 0)
                    ? std::max<int64_t>(0, n_prompt + cfg_.draft_block_size - cfg_.draft_sw_win)
                    : 0;
                if (earliest_df < draft_.floor()) {
                    cached = 0;
                }
            }
        }
        plan.start_pos = cached;
        plan.cached_tokens = cached;
        plan.fresh_tokens = n_prompt - cached;
        plan.reused_prefix = (cached > 0);
        plan.needs_full_rebuild = (cached == 0 && start_pos == 0);
        plan.cleared_draft_ring = is_solo && (cached == 0 && start_pos == 0);
        return plan;
    }

    // Begin a fail-closed KV write transaction.
    // Marks the target state corrupted until commit_write() succeeds, so any
    // early return or exception cleanly latches kv_corrupted = true.
    WriteTicket begin_write(int slot, int64_t pos0, int64_t length,
                            bool is_solo, bool uses_draft = false,
                            int64_t extra_draft_extent = 0) {
        if (pos0 < 0 || length < 0) {
            throw std::invalid_argument("begin_write requires pos0 >= 0 and length >= 0");
        }
        if (!is_solo) check_slot_index(slot);
        const int64_t cap = is_solo ? cfg_.max_context : cfg_.slot_global_cap;
        const int64_t end_pos = pos0 + length;
        if (end_pos > cap) {
            throw std::runtime_error("KV write exceeds capacity");
        }
        if (pos0 > 0) {
            const int64_t swa_oldest = is_solo ? target_swa_oldest_ : slots_[static_cast<size_t>(slot)].target_swa_oldest;
            const int64_t valid_end = is_solo ? kv_valid_end_ : slots_[static_cast<size_t>(slot)].pos;
            const bool corrupted = is_solo ? kv_corrupted_ : slots_[static_cast<size_t>(slot)].kv_corrupted;
            const PlanCheck chk = validate_swa_resume(
                static_cast<int>(cfg_.target_swa_ring_cap),
                static_cast<int>(cfg_.target_sw_win),
                swa_oldest,
                static_cast<int>(pos0),
                static_cast<int>(valid_end),
                corrupted);
            if (!chk) {
                throw std::runtime_error(chk.reason);
            }
        }

        const int64_t inv_end = end_pos + (uses_draft ? extra_draft_extent : 0);
        if (is_solo) {
            // Invalidate any batch slot > 0 overlapping the solo write interval.
            if (cfg_.max_batch > 1) {
                for (int s = 1; s < cfg_.max_batch; ++s) {
                    if (solo_overlaps_slot(inv_end, s)) {
                        invalidate_slot(s);
                    }
                }
            }
            detach_cow_if_mutated(0, static_cast<size_t>(pos0));
            kv_corrupted_ = true;
            slots_[0].kv_corrupted = true;
            if (pos0 == 0) {
                solo_cached_prompt_.clear();
                kv_valid_end_ = 0;
                target_swa_oldest_ = 0;
                draft_.reset();
                slots_[0].cached_prompt.clear();
                slots_[0].pos = 0;
                slots_[0].target_swa_oldest = 0;
                slots_[0].checkpoints.clear();
            } else if (pos0 < static_cast<int64_t>(solo_cached_prompt_.size())) {
                solo_cached_prompt_.resize(static_cast<size_t>(pos0));
                if (pos0 < static_cast<int64_t>(slots_[0].cached_prompt.size())) {
                    slots_[0].cached_prompt.resize(static_cast<size_t>(pos0));
                }
                slots_[0].checkpoints.truncate(static_cast<size_t>(pos0));
            }
        } else {
            // Batch slot isolation rules.
            if (slot == 0) {
                detach_cow_if_mutated(0, static_cast<size_t>(pos0));
                draft_.dirty = true;
                solo_cached_prompt_.clear();
                kv_valid_end_ = 0;
                kv_corrupted_ = true;
            } else {
                const int64_t solo_extent = std::max(
                    static_cast<int64_t>(solo_cached_prompt_.size()), kv_valid_end_);
                if (solo_overlaps_slot(solo_extent, slot)) {
                    invalidate_solo();
                }
                detach_cow_if_mutated(slot, static_cast<size_t>(pos0));
            }
            auto& st = slots_[static_cast<size_t>(slot)];
            st.kv_corrupted = true;
            if (pos0 == 0) {
                st.cached_prompt.clear();
                st.pos = 0;
                st.target_swa_oldest = 0;
                st.checkpoints.clear();
            } else if (pos0 < static_cast<int64_t>(st.cached_prompt.size())) {
                st.cached_prompt.resize(static_cast<size_t>(pos0));
                st.checkpoints.truncate(static_cast<size_t>(pos0));
            }
        }

        WriteTicket tk;
        tk.active = true;
        tk.is_solo = is_solo;
        tk.slot = is_solo ? 0 : slot;
        tk.pos0 = pos0;
        tk.planned_end = end_pos;
        tk.inv_end_pos = inv_end;
        tk.uses_draft = uses_draft;
        tk.epoch = ++next_epoch_;
        active_epoch_[static_cast<size_t>(tk.slot)] = tk.epoch;
        return tk;
    }

    // Record target SWA ring write progress (called per chunk or speculative verify).
    void note_target_write(int slot, int64_t pos0, int64_t count, bool is_solo = true) {
        if (count <= 0 || cfg_.target_swa_ring_cap <= 0) return;
        const int64_t ev = pos0 + count - cfg_.target_swa_ring_cap;
        if (ev <= 0) return;
        if (is_solo) {
            if (ev > target_swa_oldest_) target_swa_oldest_ = ev;
            if (ev > slots_[0].target_swa_oldest) slots_[0].target_swa_oldest = ev;
        } else {
            check_slot_index(slot);
            if (ev > slots_[static_cast<size_t>(slot)].target_swa_oldest) {
                slots_[static_cast<size_t>(slot)].target_swa_oldest = ev;
            }
            if (slot == 0 && ev > target_swa_oldest_) {
                target_swa_oldest_ = ev;
            }
        }
    }

    void note_draft_write(int64_t pos0, int64_t count) noexcept {
        if (count <= 0) return;
        draft_.record_write(pos0 + count, cfg_.draft_kv_ring_cap);
    }

    void note_draft_skipped_taps(int64_t exclusive_end) noexcept {
        draft_.note_skipped_taps(exclusive_end);
    }

    void mark_draft_dirty() noexcept {
        draft_.dirty = true;
    }

    // Commit a previously opened WriteTicket.
    void commit_write(WriteTicket& tk,
                      const std::vector<int32_t>& committed_prompt,
                      int64_t actual_end_pos,
                      bool update_cached_prompt = true) {
        if (!tk.active || tk.epoch != active_epoch_[static_cast<size_t>(tk.slot)]) {
            throw std::logic_error("commit_write called with inactive or stale WriteTicket");
        }
        const int64_t cap = tk.is_solo ? cfg_.max_context : cfg_.slot_global_cap;
        if (actual_end_pos < 0 || actual_end_pos > cap) {
            throw std::runtime_error("commit_write actual_end_pos out of range");
        }
        // Advance SWA watermark across written interval.
        if (actual_end_pos > tk.pos0) {
            note_target_write(tk.slot, tk.pos0, actual_end_pos - tk.pos0, tk.is_solo);
        }
        if (tk.is_solo) {
            kv_valid_end_ = actual_end_pos;
            kv_corrupted_ = false;
            if (update_cached_prompt) {
                solo_cached_prompt_ = committed_prompt;
            }
            if (tk.uses_draft) {
                draft_.end = actual_end_pos;
                draft_.dirty = false;
            }
            // Mirror into batch slot 0 only when solo fits inside slot_global_cap.
            if (actual_end_pos <= cfg_.slot_global_cap &&
                (!update_cached_prompt ||
                 static_cast<int64_t>(committed_prompt.size()) <= cfg_.slot_global_cap)) {
                if (update_cached_prompt) {
                    slots_[0].cached_prompt = committed_prompt;
                    slots_[0].pos = static_cast<int64_t>(committed_prompt.size());
                } else {
                    slots_[0].pos = actual_end_pos;
                }
                slots_[0].target_swa_oldest = target_swa_oldest_;
                slots_[0].kv_corrupted = false;
            } else {
                detach_cow_unconditional(0);
                slots_[0].cached_prompt.clear();
                slots_[0].pos = 0;
                slots_[0].target_swa_oldest = 0;
                slots_[0].kv_corrupted = true;
                slots_[0].checkpoints.clear();
            }
        } else {
            auto& st = slots_[static_cast<size_t>(tk.slot)];
            if (update_cached_prompt) {
                st.cached_prompt = committed_prompt;
            }
            st.pos = actual_end_pos;
            st.kv_corrupted = false;
            if (tk.slot == 0) {
                if (update_cached_prompt) solo_cached_prompt_ = committed_prompt;
                kv_valid_end_ = actual_end_pos;
                target_swa_oldest_ = st.target_swa_oldest;
                kv_corrupted_ = false;
                draft_.dirty = true;
            }
        }
        tk.active = false;
    }

    // Roll back a cancelled/failed WriteTicket, latching kv_corrupted = true until pos0 = 0.
    void rollback_write(WriteTicket& tk) noexcept {
        if (!tk.active) return;
        if (tk.epoch == active_epoch_[static_cast<size_t>(tk.slot)]) {
            if (tk.is_solo) {
                invalidate_solo();
            } else {
                invalidate_slot(tk.slot);
                if (tk.slot == 0) invalidate_solo();
            }
            ++active_epoch_[static_cast<size_t>(tk.slot)];
        }
        tk.active = false;
    }

    void invalidate_solo() noexcept {
        detach_cow_unconditional(0);
        solo_cached_prompt_.clear();
        kv_valid_end_ = 0;
        target_swa_oldest_ = 0;
        draft_.reset();
        kv_corrupted_ = true;
        if (!slots_.empty()) {
            slots_[0].cached_prompt.clear();
            slots_[0].pos = 0;
            slots_[0].target_swa_oldest = 0;
            slots_[0].kv_corrupted = true;
            slots_[0].checkpoints.clear();
        }
    }

    void invalidate_slot(int slot) noexcept {
        if (slot < 0 || slot >= cfg_.max_batch) return;
        detach_cow_unconditional(slot);
        auto& st = slots_[static_cast<size_t>(slot)];
        st.cached_prompt.clear();
        st.pos = 0;
        st.target_swa_oldest = 0;
        st.kv_corrupted = true;
        st.checkpoints.clear();
        if (slot == 0) {
            solo_cached_prompt_.clear();
            kv_valid_end_ = 0;
            target_swa_oldest_ = 0;
            draft_.reset();
            kv_corrupted_ = true;
        }
    }

    // Validate a lockstep batch decode step across active slots.
    PlanCheck validate_batch_step(const std::vector<int>& active_slots,
                                  const std::vector<int64_t>& positions) const {
        if (active_slots.size() != positions.size()) {
            return {false, "validate_batch_step size mismatch"};
        }
        if (active_slots.empty()) return {true, ""};
        if (cfg_.max_batch <= 1) {
            return {false, "batch decode requires max_batch > 1"};
        }
        std::vector<uint8_t> seen(static_cast<size_t>(cfg_.max_batch), 0);
        for (size_t i = 0; i < active_slots.size(); ++i) {
            const int s = active_slots[i];
            if (s < 0 || s >= cfg_.max_batch) return {false, "invalid batch slot"};
            if (seen[static_cast<size_t>(s)]) return {false, "duplicate batch slot"};
            seen[static_cast<size_t>(s)] = 1;
            const auto& st = slots_[static_cast<size_t>(s)];
            if (st.kv_corrupted) return {false, "batch slot KV is corrupted"};
            if (positions[i] < 0 || positions[i] >= cfg_.slot_global_cap) {
                return {false, "batch slot position out of range"};
            }
            if (positions[i] != st.pos) {
                return {false, "batch slot position mismatch"};
            }
        }
        return {true, ""};
    }

    // Commit one lockstep batch decode step across active slots (enforces solo overlap invalidation).
    void commit_batch_step(const std::vector<int>& active_slots,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int64_t>& positions) {
        if (active_slots.size() != tokens.size() || active_slots.size() != positions.size()) {
            throw std::invalid_argument("commit_batch_step size mismatch");
        }
        const PlanCheck chk = validate_batch_step(active_slots, positions);
        if (!chk) {
            throw std::runtime_error(chk.reason);
        }
        const int64_t solo_extent = std::max(
            static_cast<int64_t>(solo_cached_prompt_.size()), kv_valid_end_);
        for (int s : active_slots) {
            if (s > 0 && solo_overlaps_slot(solo_extent, s)) {
                invalidate_solo();
                break;
            }
        }
        for (size_t i = 0; i < active_slots.size(); ++i) {
            const int s = active_slots[i];
            const int64_t p = positions[i];
            auto& st = slots_[static_cast<size_t>(s)];
            if (p == static_cast<int64_t>(st.cached_prompt.size())) {
                st.cached_prompt.push_back(tokens[i]);
            }
            st.pos = p + 1;
            note_target_write(s, p, 1, false);
            if (s == 0) {
                draft_.dirty = true;
                target_swa_oldest_ = st.target_swa_oldest;
                kv_valid_end_ = p + 1;
                if (p == static_cast<int64_t>(solo_cached_prompt_.size())) {
                    solo_cached_prompt_.push_back(tokens[i]);
                }
            }
        }
    }

    // Save a prefix checkpoint for `slot`.
    template <typename Transfer>
    bool save_checkpoint(int slot, bool prompt_end, size_t bytes,
                         int64_t chunk, Transfer&& transfer) {
        check_slot_index(slot);
        auto& st = slots_[static_cast<size_t>(slot)];
        if (st.kv_corrupted || st.pos <= 0) return false;
        return st.checkpoints.capture(
            static_cast<size_t>(st.pos),
            st.target_swa_oldest,
            cfg_.target_swa_ring_cap,
            chunk,
            prompt_end,
            bytes,
            draft_.oldest,
            draft_.valid_from,
            std::forward<Transfer>(transfer));
    }

    // Restore best checkpoint <= match_pos for `slot`.
    template <typename Transfer>
    size_t restore_checkpoint(int slot, size_t match_pos, Transfer&& transfer) {
        check_slot_index(slot);
        auto& st = slots_[static_cast<size_t>(slot)];
        int64_t restored_draft_oldest = draft_.oldest;
        int64_t restored_draft_valid = draft_.valid_from;
        const size_t resume = st.checkpoints.restore(
            match_pos, st.target_swa_oldest, cfg_.target_sw_win,
            slot == 0 ? &restored_draft_oldest : nullptr,
            slot == 0 ? &restored_draft_valid : nullptr,
            std::forward<Transfer>(transfer));
        if (resume > 0 && resume <= st.cached_prompt.size()) {
            st.pos = static_cast<int64_t>(resume);
            st.kv_corrupted = false;
            if (slot == 0) {
                target_swa_oldest_ = st.target_swa_oldest;
                draft_.oldest = restored_draft_oldest;
                draft_.valid_from = restored_draft_valid;
            }
        }
        return resume;
    }

    // Create an immutable copy-on-write prefix share from src_slot into dst_slot.
    // Any subsequent truncating/overwriting mutation on either slot detaches only
    // the mutating slot, leaving the sibling's immutable prefix intact.
    uint64_t cow_fork(int src_slot, int dst_slot,
                      size_t fork_len = std::numeric_limits<size_t>::max()) {
        check_slot_index(src_slot);
        check_slot_index(dst_slot);
        if (src_slot == dst_slot) {
            throw std::invalid_argument("cow_fork requires distinct src_slot and dst_slot");
        }
        auto& src = slots_[static_cast<size_t>(src_slot)];
        if (src.kv_corrupted) {
            throw std::runtime_error("cow_fork source slot KV is corrupted");
        }
        const size_t len = std::min(fork_len, src.cached_prompt.size());
        if (len == 0) {
            throw std::invalid_argument("cow_fork requires non-empty prefix");
        }

        // Reuse existing immutable block if src already shares an exact matching block.
        uint64_t block_id = 0;
        if (src.shared_prefix_id != 0 && src.shared_prefix_len == len) {
            block_id = src.shared_prefix_id;
            auto it = shared_blocks_.find(block_id);
            if (it == shared_blocks_.end()) {
                throw std::logic_error("cow_fork dangling shared prefix block");
            }
            ++it->second.refcount;
        } else {
            detach_cow_unconditional(src_slot);
            block_id = ++next_block_id_;
            ImmutablePrefixBlock blk;
            blk.id = block_id;
            blk.refcount = 2;
            blk.immutable = true;
            blk.tokens.assign(src.cached_prompt.begin(),
                              src.cached_prompt.begin() + static_cast<std::ptrdiff_t>(len));
            blk.target_swa_oldest = src.target_swa_oldest;
            shared_blocks_.emplace(block_id, std::move(blk));
            src.shared_prefix_id = block_id;
            src.shared_prefix_len = len;
        }

        detach_cow_unconditional(dst_slot);
        auto& dst = slots_[static_cast<size_t>(dst_slot)];
        const auto& blk = shared_blocks_.at(block_id);
        dst.cached_prompt = blk.tokens;
        dst.pos = static_cast<int64_t>(len);
        dst.target_swa_oldest = blk.target_swa_oldest;
        dst.kv_corrupted = false;
        dst.checkpoints.clear();
        dst.shared_prefix_id = block_id;
        dst.shared_prefix_len = len;
        return block_id;
    }

    // Explicit CoW detach for a slot before out-of-band mutation.
    void detach_cow(int slot) noexcept {
        if (slot < 0 || slot >= cfg_.max_batch) return;
        detach_cow_unconditional(slot);
    }

    // Full structural invariant verification across solo state, batch slots,
    // draft ring high-water marks, and CoW immutable prefix refcounts.
    PlanCheck check_invariants() const {
        if (!cfg_.valid()) return {false, "invalid config"};
        if (kv_valid_end_ < 0 || kv_valid_end_ > cfg_.max_context) {
            return {false, "kv_valid_end out of range"};
        }
        if (target_swa_oldest_ < 0) return {false, "target_swa_oldest negative"};
        if (cfg_.draft_kv_ring_cap > 0) {
            const int64_t expected_old =
                draft_.written > cfg_.draft_kv_ring_cap
                    ? draft_.written - cfg_.draft_kv_ring_cap
                    : 0;
            if (draft_.oldest != expected_old) {
                return {false, "draft ring oldest mismatch"};
            }
        }
        std::unordered_map<uint64_t, uint64_t> counted_refs;
        for (int s = 0; s < cfg_.max_batch; ++s) {
            const auto& st = slots_[static_cast<size_t>(s)];
            if (st.pos < 0 || st.pos > cfg_.slot_global_cap) {
                return {false, "slot pos out of range"};
            }
            if (st.target_swa_oldest < 0) {
                return {false, "slot target_swa_oldest negative"};
            }
            if (st.shared_prefix_id != 0) {
                auto it = shared_blocks_.find(st.shared_prefix_id);
                if (it == shared_blocks_.end()) {
                    return {false, "dangling slot shared_prefix_id"};
                }
                const auto& blk = it->second;
                if (!blk.immutable) return {false, "shared prefix block must be immutable"};
                if (st.shared_prefix_len != blk.tokens.size()) {
                    return {false, "shared_prefix_len mismatch"};
                }
                if (st.kv_corrupted) {
                    return {false, "corrupted slot must detach shared prefix"};
                }
                if (st.cached_prompt.size() < blk.tokens.size() ||
                    !std::equal(blk.tokens.begin(), blk.tokens.end(), st.cached_prompt.begin())) {
                    return {false, "slot mutated immutable shared prefix"};
                }
                ++counted_refs[st.shared_prefix_id];
            } else if (st.shared_prefix_len != 0) {
                return {false, "non-zero shared_prefix_len without block id"};
            }
        }
        for (const auto& kv : shared_blocks_) {
            if (kv.second.refcount == 0) {
                return {false, "leaked zero-refcount shared block"};
            }
            auto it = counted_refs.find(kv.first);
            if (it == counted_refs.end() || it->second != kv.second.refcount) {
                return {false, "shared block refcount mismatch"};
            }
        }
        if (counted_refs.size() != shared_blocks_.size()) {
            return {false, "extra counted shared block"};
        }
        return {true, ""};
    }

private:
    void check_slot_index(int slot) const {
        if (slot < 0 || slot >= cfg_.max_batch) {
            throw std::invalid_argument("invalid slot index");
        }
    }

    void detach_cow_if_mutated(int slot, size_t write_pos0) noexcept {
        auto& st = slots_[static_cast<size_t>(slot)];
        if (st.shared_prefix_id != 0 && write_pos0 < st.shared_prefix_len) {
            detach_cow_unconditional(slot);
        }
    }

    void detach_cow_unconditional(int slot) noexcept {
        auto& st = slots_[static_cast<size_t>(slot)];
        const uint64_t bid = st.shared_prefix_id;
        if (bid == 0) return;
        st.shared_prefix_id = 0;
        st.shared_prefix_len = 0;
        auto it = shared_blocks_.find(bid);
        if (it != shared_blocks_.end()) {
            if (it->second.refcount <= 1) {
                shared_blocks_.erase(it);
            } else {
                --it->second.refcount;
            }
        }
    }

    KvLedgerConfig cfg_{};
    int64_t kv_valid_end_ = 0;
    int64_t target_swa_oldest_ = 0;
    bool kv_corrupted_ = false;
    std::vector<int32_t> solo_cached_prompt_;
    DraftRingState draft_{};
    std::vector<SlotLedgerState> slots_;
    std::unordered_map<uint64_t, ImmutablePrefixBlock> shared_blocks_;
    uint64_t next_block_id_ = 0;
    uint64_t next_epoch_ = 0;
    std::vector<uint64_t> active_epoch_;
};

}  // namespace strata::glimmer::kv
