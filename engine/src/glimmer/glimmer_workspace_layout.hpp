#pragma once
// engine/src/glimmer/glimmer_workspace_layout.hpp - Pure host workspace layout planner,
// itemized VRAM accounting, concurrent-stream lifetime/alias verifier, and GraphCache state machine.
//
// Host-only C++17/C++20 header: zero GPU runtime dependencies, no hardcoded draft-width literals.

#include "glimmer_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer::layout {

// ---- Overflow-checked byte and alignment arithmetic ----

inline constexpr bool is_power_of_two(size_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

inline constexpr bool checked_add(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

inline constexpr bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline constexpr bool checked_align_up(size_t value, size_t align, size_t& out) noexcept {
    if (!is_power_of_two(align)) return false;
    const size_t mask = align - 1u;
    if (value > (std::numeric_limits<size_t>::max)() - mask) return false;
    out = (value + mask) & ~mask;
    return true;
}

// ---- Itemized workspace categories ----

enum class WorkspaceCategory : uint8_t {
    TargetKv = 0,
    DraftKv,
    NcDeqScratch,
    PrefillScratch,
    Taps,
    SharedAct,
    ArenaA,
    ArenaB,
    Res,
    XNorm,
    Logits,
    KvPartO,
    DraftScratch,
    LtWorkspace,
    Misc,
    Count
};

inline constexpr const char* workspace_category_name(WorkspaceCategory c) noexcept {
    switch (c) {
    case WorkspaceCategory::TargetKv:       return "target_kv";
    case WorkspaceCategory::DraftKv:        return "draft_kv";
    case WorkspaceCategory::NcDeqScratch:   return "nc_deq_scratch";
    case WorkspaceCategory::PrefillScratch: return "pf_scratch";
    case WorkspaceCategory::Taps:           return "taps";
    case WorkspaceCategory::SharedAct:      return "shared_act";
    case WorkspaceCategory::ArenaA:         return "arena_a";
    case WorkspaceCategory::ArenaB:         return "arena_b";
    case WorkspaceCategory::Res:            return "res";
    case WorkspaceCategory::XNorm:          return "x_norm";
    case WorkspaceCategory::Logits:         return "logits";
    case WorkspaceCategory::KvPartO:        return "kv_part_o";
    case WorkspaceCategory::DraftScratch:   return "draft_scratch";
    case WorkspaceCategory::LtWorkspace:    return "lt_ws";
    case WorkspaceCategory::Misc:           return "misc";
    case WorkspaceCategory::Count:          return "count";
    }
    return "unknown";
}

// ---- Execution phases and lifetime intervals ----

namespace phase {
inline constexpr int kAttentionProj   = 0;
inline constexpr int kAttentionKv     = 1;
inline constexpr int kAttentionOut    = 2;
inline constexpr int kFfnProj         = 3;
inline constexpr int kFfnDown         = 4;
inline constexpr int kTapIngest       = 5;
inline constexpr int kLmHead          = 6;
inline constexpr int kDFlashDraft     = 7;
inline constexpr int kPrefillTiledDeq = 8;
inline constexpr int kPersistentEnd   = 9;
} // namespace phase

struct BufferLifetimeInterval {
    std::string name;
    WorkspaceCategory category = WorkspaceCategory::Misc;
    size_t offset = 0;
    size_t size = 0;
    int stream_id = 0;
    int start_phase = 0;
    int end_phase = phase::kPersistentEnd; // exclusive
    int min_tokens = 1;
    int max_tokens = (std::numeric_limits<int>::max)();
    bool aliased = false;
    std::string alias_of;
};

struct StreamSyncEdge {
    int src_stream = 0;
    int src_end_phase = 0;   // source must finish strictly before src_end_phase
    int dst_stream = 0;
    int dst_start_phase = 0; // destination starts at or after dst_start_phase
};

inline constexpr bool byte_ranges_overlap(size_t off_a, size_t len_a,
                                          size_t off_b, size_t len_b) noexcept {
    if (len_a == 0u || len_b == 0u) return false;
    if (off_a == off_b) return true;
    if (off_a < off_b) {
        return (off_b - off_a) < len_a;
    }
    return (off_a - off_b) < len_b;
}

inline constexpr bool token_regimes_overlap(const BufferLifetimeInterval& a,
                                            const BufferLifetimeInterval& b) noexcept {
    return !(a.max_tokens < b.min_tokens || b.max_tokens < a.min_tokens);
}

inline constexpr bool phases_overlap(const BufferLifetimeInterval& a,
                                     const BufferLifetimeInterval& b) noexcept {
    return !(a.end_phase <= b.start_phase || b.end_phase <= a.start_phase);
}

inline bool ordered_by_sync(const BufferLifetimeInterval& src,
                            const BufferLifetimeInterval& dst,
                            const std::vector<StreamSyncEdge>& edges) noexcept {
    if (src.stream_id == dst.stream_id) {
        return src.end_phase <= dst.start_phase;
    }
    for (const StreamSyncEdge& e : edges) {
        if (e.src_stream == src.stream_id &&
            e.dst_stream == dst.stream_id &&
            src.end_phase <= e.src_end_phase &&
            e.dst_start_phase <= dst.start_phase) {
            return true;
        }
    }
    return false;
}

inline bool intervals_conflict(const BufferLifetimeInterval& a,
                               const BufferLifetimeInterval& b,
                               const std::vector<StreamSyncEdge>& edges,
                               bool check_cross_stream = true) noexcept {
    if (!byte_ranges_overlap(a.offset, a.size, b.offset, b.size)) {
        return false;
    }
    if (!token_regimes_overlap(a, b)) {
        return false;
    }
    if (a.stream_id == b.stream_id) {
        return phases_overlap(a, b);
    }
    if (!check_cross_stream) {
        return false;
    }
    // Cross-stream buffers can run concurrently unless explicitly ordered by a sync edge.
    return !ordered_by_sync(a, b, edges) && !ordered_by_sync(b, a, edges);
}

// ---- WorkspaceLayoutConfig and WorkspaceLayoutPlan ----

struct WorkspaceLayoutConfig {
    size_t n_embd = 6656;
    size_t n_ff = 19968;
    size_t n_head = 32;
    size_t n_kv = 2;
    size_t head_dim = 128;
    size_t vocab_size = 202048;

    size_t max_chunk = 256;
    size_t max_draft = 1;       // caller specifies block/verify width (no hardcoded default of 16)
    size_t verify_tokens = 1;   // active verify width (e.g. 1, 16, 32)
    size_t max_kv_splits = 128;
    size_t max_batch = 1;

    size_t target_layers_on_dev = 1;
    size_t draft_layers = 0;
    size_t draft_n_kv = 8;
    size_t draft_head_dim = 128;
    size_t draft_selector_rank = 256;
    size_t draft_conv_proj_out = 1664;

    size_t slot_global_cap = 4096;
    size_t slot_swa_cap = 2048;
    size_t draft_kv_cap = 2048;
    size_t kv_row_bytes = 512;
    size_t max_k = 19968;

    size_t nc_deq_bytes = 64ull * 1024ull * 1024ull;
    size_t pf_scratch_bytes = 0;
    size_t taps_bytes = 0;
    size_t lt_ws_bytes = 8ull * 1024ull * 1024ull;
    size_t nc_act_img_bytes = 0;
    size_t alignment = 256;

    bool is_tail = true;
    bool is_draft = false;
    bool need_kv_split = true;

    bool allow_logits_alias_res = true;
    bool allow_kv_part_o_alias_nc_deq = true;
    bool allow_df_ctx_alias_branch = true;
    bool overlapped_draft_stream = false;
    int draft_stream_id = 1;
    int max_split_kv_tokens = 0; // 0 means max_draft
};

struct WorkspaceLayoutPlan {
    size_t alignment = 256;
    size_t total_bytes = 0;
    std::array<size_t, static_cast<size_t>(WorkspaceCategory::Count)> category_bytes{};
    std::vector<BufferLifetimeInterval> intervals;
    std::vector<StreamSyncEdge> sync_edges;

    size_t category_sum() const noexcept {
        size_t sum = 0;
        for (size_t b : category_bytes) sum += b;
        return sum;
    }

    const BufferLifetimeInterval* find(const std::string& name) const noexcept {
        for (const auto& iv : intervals) {
            if (iv.name == name) return &iv;
        }
        return nullptr;
    }

    bool allocate(const std::string& name, WorkspaceCategory cat, size_t size_bytes,
                  int stream_id, int start_phase, int end_phase,
                  int min_tokens, int max_tokens,
                  size_t& out_offset, std::string& err) {
        if (size_bytes == 0u) {
            out_offset = total_bytes;
            return true;
        }
        size_t aligned_off = 0;
        if (!checked_align_up(total_bytes, alignment, aligned_off)) {
            err = "Workspace alignment overflow allocating '" + name + "'";
            return false;
        }
        size_t next_end = 0;
        if (!checked_add(aligned_off, size_bytes, next_end)) {
            err = "Workspace size overflow allocating '" + name + "'";
            return false;
        }
        const size_t pad = aligned_off - total_bytes;
        const size_t charge = pad + size_bytes;
        size_t new_cat = 0;
        if (!checked_add(category_bytes[static_cast<size_t>(cat)], charge, new_cat)) {
            err = "Workspace category counter overflow allocating '" + name + "'";
            return false;
        }
        total_bytes = next_end;
        category_bytes[static_cast<size_t>(cat)] = new_cat;
        out_offset = aligned_off;
        intervals.push_back(BufferLifetimeInterval{
            name, cat, aligned_off, size_bytes,
            stream_id, start_phase, end_phase,
            min_tokens, max_tokens, false, ""});
        return true;
    }

    bool add_alias(const std::string& name, WorkspaceCategory cat,
                   const std::string& base_name, size_t byte_offset_from_base, size_t size_bytes,
                   int stream_id, int start_phase, int end_phase,
                   int min_tokens, int max_tokens, std::string& err) {
        const BufferLifetimeInterval* base = find(base_name);
        if (!base) {
            err = "Cannot alias '" + name + "' to missing buffer '" + base_name + "'";
            return false;
        }
        size_t end_in_base = 0;
        if (!checked_add(byte_offset_from_base, size_bytes, end_in_base)) {
            err = "Alias offset overflow for '" + name + "' -> '" + base_name + "'";
            return false;
        }
        if (end_in_base > base->size) {
            err = "Alias '" + name + "' (" + std::to_string(end_in_base) +
                  " B) exceeds backing buffer '" + base_name + "' (" +
                  std::to_string(base->size) + " B)";
            return false;
        }
        size_t abs_off = 0;
        if (!checked_add(base->offset, byte_offset_from_base, abs_off)) {
            err = "Alias absolute offset overflow for '" + name + "'";
            return false;
        }
        intervals.push_back(BufferLifetimeInterval{
            name, cat, abs_off, size_bytes,
            stream_id, start_phase, end_phase,
            min_tokens, max_tokens, true, base_name});
        return true;
    }

    bool verify_non_overlap(std::string& err, bool check_cross_stream = true) const {
        if (!is_power_of_two(alignment)) {
            err = "Workspace alignment must be a power of two";
            return false;
        }
        for (size_t i = 0; i < intervals.size(); ++i) {
            const auto& a = intervals[i];
            if (!a.aliased && (a.offset % alignment) != 0u) {
                err = "Buffer '" + a.name + "' is misaligned for alignment " + std::to_string(alignment);
                return false;
            }
            size_t end_a = 0;
            if (!checked_add(a.offset, a.size, end_a) || end_a > total_bytes) {
                err = "Buffer '" + a.name + "' exceeds workspace total_bytes";
                return false;
            }
            for (size_t j = i + 1u; j < intervals.size(); ++j) {
                const auto& b = intervals[j];
                if (intervals_conflict(a, b, sync_edges, check_cross_stream)) {
                    err = "Lifetime/alias conflict between '" + a.name + "' (stream=" +
                          std::to_string(a.stream_id) + ", [" + std::to_string(a.offset) + "," +
                          std::to_string(a.offset + a.size) + "), T=" +
                          std::to_string(a.min_tokens) + ".." + std::to_string(a.max_tokens) +
                          ") and '" + b.name + "' (stream=" + std::to_string(b.stream_id) +
                          ", [" + std::to_string(b.offset) + "," + std::to_string(b.offset + b.size) +
                          "), T=" + std::to_string(b.min_tokens) + ".." +
                          std::to_string(b.max_tokens) + ")";
                    return false;
                }
            }
        }
        if (category_sum() != total_bytes) {
            err = "Itemized category_bytes sum (" + std::to_string(category_sum()) +
                  ") does not match total_bytes (" + std::to_string(total_bytes) + ")";
            return false;
        }
        return true;
    }
};

inline bool build_workspace_layout_plan(const WorkspaceLayoutConfig& cfg,
                                        WorkspaceLayoutPlan& out, std::string& err) {
    out = WorkspaceLayoutPlan{};
    if (!is_power_of_two(cfg.alignment)) {
        err = "WorkspaceLayoutConfig.alignment must be a power of two";
        return false;
    }
    if (cfg.n_embd == 0u || cfg.n_ff == 0u || cfg.n_head == 0u || cfg.head_dim == 0u ||
        cfg.vocab_size == 0u || cfg.max_chunk == 0u || cfg.max_draft == 0u ||
        cfg.verify_tokens == 0u || cfg.max_batch == 0u) {
        err = "WorkspaceLayoutConfig contains zero dimension";
        return false;
    }
    if (cfg.max_chunk > static_cast<size_t>((std::numeric_limits<int>::max)()) ||
        cfg.max_draft > static_cast<size_t>((std::numeric_limits<int>::max)()) ||
        cfg.verify_tokens > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        err = "WorkspaceLayoutConfig token width exceeds int32";
        return false;
    }
    out.alignment = cfg.alignment;

    const int kAllMinT = 1;
    const int kAllMaxT = (std::numeric_limits<int>::max)();
    const size_t active_draft = std::max(cfg.max_draft, cfg.verify_tokens);
    const size_t split_kv_cap = (cfg.max_split_kv_tokens > 0)
        ? static_cast<size_t>(cfg.max_split_kv_tokens)
        : cfg.max_draft;

    auto mul_or_err = [&](size_t a, size_t b, size_t& res, const char* label) -> bool {
        if (!checked_mul(a, b, res)) {
            err = std::string("WorkspaceLayoutConfig overflow computing ") + label;
            return false;
        }
        return true;
    };

    size_t off = 0;
    if (!out.allocate("lt_ws", WorkspaceCategory::LtWorkspace, cfg.lt_ws_bytes,
                      0, 0, phase::kPersistentEnd, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }
    if (!out.allocate("d_pos", WorkspaceCategory::Misc, sizeof(int),
                      0, 0, phase::kPersistentEnd, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }

    size_t chunk_h = 0;
    size_t res_bytes = 0;
    if (!mul_or_err(cfg.max_chunk, cfg.n_embd, chunk_h, "max_chunk*n_embd") ||
        !mul_or_err(chunk_h, sizeof(float), res_bytes, "res_bytes")) {
        return false;
    }
    if (!out.allocate("res", WorkspaceCategory::Res, res_bytes,
                      0, phase::kAttentionProj, phase::kLmHead, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }
    if (!out.allocate("x_norm", WorkspaceCategory::XNorm, res_bytes,
                      0, phase::kAttentionProj, phase::kDFlashDraft, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }

    size_t q_dim = 0;
    size_t three_q_plus = 0;
    if (!mul_or_err(cfg.n_head, cfg.head_dim, q_dim, "q_dim") ||
        !mul_or_err(3u, q_dim, three_q_plus, "3*q_dim") ||
        !checked_add(three_q_plus, 2048u, three_q_plus)) {
        if (err.empty()) err = "WorkspaceLayoutConfig overflow computing arena_a_width";
        return false;
    }
    size_t arena_a_elems = 0;
    size_t arena_a_bytes = 0;
    size_t arena_b_elems = 0;
    size_t arena_b_bytes = 0;
    if (!mul_or_err(cfg.max_chunk, std::max(cfg.n_ff, three_q_plus), arena_a_elems, "arena_a_elems") ||
        !mul_or_err(arena_a_elems, sizeof(float), arena_a_bytes, "arena_a_bytes") ||
        !mul_or_err(cfg.max_chunk, std::max(cfg.n_ff, cfg.n_embd), arena_b_elems, "arena_b_elems") ||
        !mul_or_err(arena_b_elems, sizeof(float), arena_b_bytes, "arena_b_bytes")) {
        return false;
    }

    // Arena A holds {q, k, v, attn_gate, attn_out} in attention, then {ffn_g/ffn_act} in FFN.
    if (!out.allocate("arena_a", WorkspaceCategory::ArenaA, arena_a_bytes,
                      0, phase::kAttentionProj, phase::kFfnDown, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }
    // Arena B holds {branch} during attention/FFN-down and {ffn_u} during FFN-up.
    if (!out.allocate("branch", WorkspaceCategory::ArenaB, arena_b_bytes,
                      0, phase::kAttentionProj, phase::kTapIngest, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }

    size_t k_blocks = 0;
    size_t q8_bytes = 0;
    size_t chunk_k = 0;
    size_t f16_bytes = 0;
    if (!checked_align_up(cfg.max_k, 32u, k_blocks)) {
        err = "WorkspaceLayoutConfig overflow aligning max_k";
        return false;
    }
    k_blocks /= 32u;
    if (!mul_or_err(cfg.max_chunk, k_blocks, q8_bytes, "q8_blocks") ||
        !mul_or_err(q8_bytes, 36u, q8_bytes, "q8_bytes") ||
        !mul_or_err(cfg.max_chunk, cfg.max_k, chunk_k, "max_chunk*max_k") ||
        !mul_or_err(chunk_k, sizeof(uint16_t), f16_bytes, "f16_bytes")) {
        return false;
    }
    if (!out.allocate("shared_act", WorkspaceCategory::SharedAct, std::max(q8_bytes, f16_bytes),
                      0, phase::kAttentionProj, phase::kLmHead + 1, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }
    if (cfg.nc_act_img_bytes > 0u) {
        if (!out.allocate("nc_act_img", WorkspaceCategory::SharedAct, cfg.nc_act_img_bytes,
                          0, phase::kAttentionProj, phase::kLmHead + 1, kAllMinT, kAllMaxT, off, err)) {
            return false;
        }
    }
    if (cfg.pf_scratch_bytes > 0u) {
        if (!out.allocate("pf_scratch", WorkspaceCategory::PrefillScratch, cfg.pf_scratch_bytes,
                          0, phase::kAttentionProj, phase::kPrefillTiledDeq + 1,
                          static_cast<int>(split_kv_cap + 1u), kAllMaxT, off, err)) {
            return false;
        }
    }

    if (cfg.nc_deq_bytes > 0u) {
        if (!out.allocate("nc_deq_scratch", WorkspaceCategory::NcDeqScratch, cfg.nc_deq_bytes,
                          0, phase::kAttentionProj, phase::kPrefillTiledDeq + 1,
                          static_cast<int>(split_kv_cap + 1u), kAllMaxT, off, err)) {
            return false;
        }
    }

    // Target KV cache (persistent).
    size_t per_layer_kv = 0;
    size_t target_kv_total = 0;
    if (!mul_or_err(std::max(cfg.slot_global_cap, cfg.slot_swa_cap), cfg.max_batch, per_layer_kv, "kv_cap*batch") ||
        !mul_or_err(per_layer_kv, cfg.kv_row_bytes, per_layer_kv, "per_layer_kv_bytes") ||
        !mul_or_err(per_layer_kv, cfg.target_layers_on_dev, target_kv_total, "target_kv_total")) {
        return false;
    }
    if (!out.allocate("target_kv", WorkspaceCategory::TargetKv, target_kv_total,
                      0, 0, phase::kPersistentEnd, kAllMinT, kAllMaxT, off, err)) {
        return false;
    }

    // Split-KV partial output buffer.
    if (cfg.need_kv_split && cfg.max_kv_splits > 0u) {
        size_t n_ml = 0;
        size_t kv_part_o_floats = 0;
        size_t kv_part_o_bytes = 0;
        size_t kv_ml_bytes = 0;
        if (!mul_or_err(active_draft, cfg.n_head, n_ml, "active_draft*n_head") ||
            !mul_or_err(n_ml, cfg.max_kv_splits, n_ml, "n_ml") ||
            !mul_or_err(n_ml, cfg.head_dim, kv_part_o_floats, "kv_part_o_floats") ||
            !mul_or_err(kv_part_o_floats, sizeof(float), kv_part_o_bytes, "kv_part_o_bytes") ||
            !mul_or_err(n_ml, sizeof(float), kv_ml_bytes, "kv_ml_bytes")) {
            return false;
        }
        const bool can_alias_deq = cfg.allow_kv_part_o_alias_nc_deq &&
                                   cfg.nc_deq_bytes >= kv_part_o_bytes &&
                                   active_draft <= split_kv_cap;
        if (can_alias_deq) {
            if (!out.add_alias("kv_part_o", WorkspaceCategory::KvPartO,
                               "nc_deq_scratch", 0u, kv_part_o_bytes,
                               0, phase::kAttentionKv, phase::kAttentionOut,
                               1, static_cast<int>(split_kv_cap), err)) {
                return false;
            }
        } else {
            if (!out.allocate("kv_part_o", WorkspaceCategory::KvPartO, kv_part_o_bytes,
                              0, phase::kAttentionKv, phase::kAttentionOut,
                              1, static_cast<int>(active_draft), off, err)) {
                return false;
            }
        }
        if (!out.allocate("kv_part_m", WorkspaceCategory::Misc, kv_ml_bytes,
                          0, phase::kAttentionKv, phase::kAttentionOut,
                          1, static_cast<int>(active_draft), off, err) ||
            !out.allocate("kv_part_l", WorkspaceCategory::Misc, kv_ml_bytes,
                          0, phase::kAttentionKv, phase::kAttentionOut,
                          1, static_cast<int>(active_draft), off, err)) {
            return false;
        }
    }

    // Logits buffer (on tail or draft devices).
    if (cfg.is_tail || cfg.is_draft) {
        size_t logit_elems = 0;
        size_t logit_bytes = 0;
        if (!mul_or_err(active_draft, cfg.vocab_size, logit_elems, "active_draft*vocab_size") ||
            !mul_or_err(logit_elems, sizeof(float), logit_bytes, "logit_bytes")) {
            return false;
        }
        // res is only dead after final residual norm (phase::kLmHead) and only fits if logit_bytes <= res_bytes.
        const bool can_alias_res = cfg.allow_logits_alias_res && (logit_bytes <= res_bytes);
        if (can_alias_res) {
            if (!out.add_alias("logits", WorkspaceCategory::Logits,
                               "res", 0u, logit_bytes,
                               0, phase::kLmHead, phase::kDFlashDraft,
                               1, static_cast<int>(active_draft), err)) {
                return false;
            }
        } else {
            if (!out.allocate("logits", WorkspaceCategory::Logits, logit_bytes,
                              0, phase::kLmHead, phase::kDFlashDraft,
                              1, static_cast<int>(active_draft), off, err)) {
                return false;
            }
        }
    }

    // Draft buffers and optional side-stream df_ctx.
    if (cfg.is_draft) {
        const int dstream = cfg.overlapped_draft_stream ? cfg.draft_stream_id : 0;
        if (cfg.taps_bytes > 0u) {
            if (!out.allocate("taps", WorkspaceCategory::Taps, cfg.taps_bytes,
                              dstream, phase::kTapIngest, phase::kDFlashDraft + 1,
                              kAllMinT, kAllMaxT, off, err)) {
                return false;
            }
        }
        if (cfg.allow_df_ctx_alias_branch && !cfg.overlapped_draft_stream) {
            if (!out.add_alias("df_ctx", WorkspaceCategory::DraftScratch,
                               "branch", 0u, res_bytes,
                               dstream, phase::kTapIngest, phase::kDFlashDraft,
                               kAllMinT, kAllMaxT, err)) {
                return false;
            }
        } else {
            if (!out.allocate("df_ctx", WorkspaceCategory::DraftScratch, res_bytes,
                              dstream, phase::kTapIngest, phase::kDFlashDraft,
                              kAllMinT, kAllMaxT, off, err)) {
                return false;
            }
        }
        if (cfg.draft_layers > 0u) {
            size_t df_kv_elems = 0;
            size_t df_kv_bytes = 0;
            if (!mul_or_err(cfg.draft_kv_cap, cfg.draft_n_kv, df_kv_elems, "df_kv_cap*n_kv") ||
                !mul_or_err(df_kv_elems, cfg.draft_head_dim, df_kv_elems, "df_kv_elems") ||
                !mul_or_err(df_kv_elems, sizeof(uint16_t) * 2u, df_kv_bytes, "df_kv_per_layer") ||
                !mul_or_err(df_kv_bytes, cfg.draft_layers, df_kv_bytes, "df_kv_total")) {
                return false;
            }
            if (!out.allocate("draft_kv", WorkspaceCategory::DraftKv, df_kv_bytes,
                              dstream, 0, phase::kPersistentEnd, kAllMinT, kAllMaxT, off, err)) {
                return false;
            }
        }
    }

    if (!out.verify_non_overlap(err, true)) {
        return false;
    }
    return true;
}

// ---- GraphCacheKey + GraphCacheState invalidation and retry state machine ----

struct GraphCacheKey {
    int bucket_width = 0;
    KvMode kv_mode = KvMode::Fp16;
    int ring_cap = 0;
    int batch_size = 1;
    uint64_t pointer_epoch = 0;
    bool capture_taps = false;
    bool compute_logits = true;
    int device_id = 0;

    constexpr bool valid() const noexcept {
        return bucket_width > 0 && ring_cap >= 0 && batch_size >= 1 && device_id >= 0;
    }

    constexpr bool operator==(const GraphCacheKey& o) const noexcept {
        return bucket_width == o.bucket_width &&
               kv_mode == o.kv_mode &&
               ring_cap == o.ring_cap &&
               batch_size == o.batch_size &&
               pointer_epoch == o.pointer_epoch &&
               capture_taps == o.capture_taps &&
               compute_logits == o.compute_logits &&
               device_id == o.device_id;
    }

    constexpr bool operator!=(const GraphCacheKey& o) const noexcept {
        return !(*this == o);
    }
};

enum class GraphEntryStatus : uint8_t {
    Empty = 0,
    Ready,
    Cooldown,
    Disabled
};

enum class GraphLookupAction : uint8_t {
    UseCached = 0,
    Capture,
    SkipCooldown,
    SkipDisabled
};

struct GraphCacheEntry {
    GraphCacheKey key;
    GraphEntryStatus status = GraphEntryStatus::Empty;
    uint64_t handle_generation = 0;
    int consecutive_failures = 0;
    uint64_t next_retry_step = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t captures = 0;
    uint64_t capture_failures = 0;
    uint64_t launch_failures = 0;
    uint64_t invalidations = 0;
};

struct GraphCacheState {
    uint64_t current_step = 0;
    uint64_t pointer_epoch = 0;
    uint64_t next_generation = 1;
    int max_retries = 3;
    uint64_t base_cooldown_steps = 4;
    std::vector<GraphCacheEntry> entries;

    explicit GraphCacheState(int max_retries_in = 3, uint64_t base_cooldown_in = 4) noexcept
        : max_retries(std::max(1, max_retries_in)),
          base_cooldown_steps(std::max<uint64_t>(1u, base_cooldown_in)) {}

    void advance_step(uint64_t delta = 1u) noexcept {
        current_step += delta;
    }

    GraphCacheEntry* find_entry(const GraphCacheKey& key) noexcept {
        for (auto& e : entries) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }

    const GraphCacheEntry* find_entry(const GraphCacheKey& key) const noexcept {
        for (const auto& e : entries) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }

    GraphLookupAction begin_lookup(const GraphCacheKey& key) {
        if (!key.valid() || key.pointer_epoch != pointer_epoch) {
            return GraphLookupAction::SkipDisabled;
        }
        GraphCacheEntry* e = find_entry(key);
        if (!e) {
            GraphCacheEntry created;
            created.key = key;
            created.status = GraphEntryStatus::Empty;
            created.misses = 1u;
            entries.push_back(created);
            return GraphLookupAction::Capture;
        }
        if (e->status == GraphEntryStatus::Ready) {
            ++e->hits;
            return GraphLookupAction::UseCached;
        }
        if (e->status == GraphEntryStatus::Disabled) {
            ++e->misses;
            return GraphLookupAction::SkipDisabled;
        }
        if (e->status == GraphEntryStatus::Cooldown) {
            if (current_step < e->next_retry_step) {
                ++e->misses;
                return GraphLookupAction::SkipCooldown;
            }
            ++e->misses;
            return GraphLookupAction::Capture;
        }
        ++e->misses;
        return GraphLookupAction::Capture;
    }

    uint64_t record_capture_success(const GraphCacheKey& key) {
        GraphCacheEntry* e = find_entry(key);
        if (!e) {
            GraphCacheEntry created;
            created.key = key;
            entries.push_back(created);
            e = &entries.back();
        }
        e->status = GraphEntryStatus::Ready;
        e->handle_generation = next_generation++;
        e->consecutive_failures = 0;
        e->next_retry_step = 0;
        ++e->captures;
        return e->handle_generation;
    }

    void record_capture_failure(const GraphCacheKey& key) {
        GraphCacheEntry* e = find_entry(key);
        if (!e) {
            GraphCacheEntry created;
            created.key = key;
            entries.push_back(created);
            e = &entries.back();
        }
        e->handle_generation = 0;
        ++e->capture_failures;
        ++e->consecutive_failures;
        if (e->consecutive_failures >= max_retries) {
            e->status = GraphEntryStatus::Disabled;
            e->next_retry_step = 0;
        } else {
            e->status = GraphEntryStatus::Cooldown;
            const int shift = std::min(e->consecutive_failures - 1, 16);
            e->next_retry_step = current_step + (base_cooldown_steps << shift);
        }
    }

    void record_launch_failure(const GraphCacheKey& key) {
        GraphCacheEntry* e = find_entry(key);
        if (!e) return;
        e->handle_generation = 0;
        ++e->launch_failures;
        ++e->consecutive_failures;
        if (e->consecutive_failures >= max_retries) {
            e->status = GraphEntryStatus::Disabled;
            e->next_retry_step = 0;
        } else {
            e->status = GraphEntryStatus::Cooldown;
            const int shift = std::min(e->consecutive_failures - 1, 16);
            e->next_retry_step = current_step + (base_cooldown_steps << shift);
        }
    }

    void bump_pointer_epoch() noexcept {
        ++pointer_epoch;
        for (auto& e : entries) {
            if (e.status != GraphEntryStatus::Empty) {
                e.status = GraphEntryStatus::Empty;
                e.handle_generation = 0;
                ++e.invalidations;
            }
        }
    }

    void invalidate_device(int device_id) noexcept {
        for (auto& e : entries) {
            if (e.key.device_id == device_id && e.status != GraphEntryStatus::Empty) {
                e.status = GraphEntryStatus::Empty;
                e.handle_generation = 0;
                e.consecutive_failures = 0;
                e.next_retry_step = 0;
                ++e.invalidations;
            }
        }
    }

    size_t ready_count() const noexcept {
        size_t n = 0;
        for (const auto& e : entries) {
            if (e.status == GraphEntryStatus::Ready) ++n;
        }
        return n;
    }
};

} // namespace strata::glimmer::layout
